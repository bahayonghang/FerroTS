"""Exercise the P3 supervisor using local processes and simulated GPU queries."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/validation"))
import p3_budget


GPU0 = "GPU-test-0"
GPU1 = "GPU-test-1"
GIB = 2**30
MIB = 2**20

TREE_SCRIPT = """
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(6)"])
marker = Path(sys.argv[1])
pending = marker.with_suffix(".tmp")
pending.write_text(json.dumps([os.getpid(), child.pid]))
pending.replace(marker)
if sys.argv[2] == "wait":
    child.wait()
"""

WAIT_FOR_RELEASE = """
import sys
import time
from pathlib import Path

marker, release = map(Path, sys.argv[1:])
marker.touch()
deadline = time.monotonic() + 6
while not release.exists() and time.monotonic() < deadline:
    time.sleep(0.01)
if not release.exists():
    sys.exit(2)
"""


def python_command(code, *args):
    return [sys.executable, "-c", code, *(str(arg) for arg in args)]


def await_condition(condition, error):
    deadline = time.monotonic() + 4
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError(error)
        time.sleep(0.01)


def process_is_live(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state not in {"Z", "X"}


class BudgetTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.suite = folder / "suite"
        self.suite.mkdir()
        self.target = folder / "target"
        self.target.mkdir()
        self.approval = dict(
            gpu_seconds=10, disk_bytes=GIB, disk_stop_bytes=GIB - MIB, gpu_uuids=[GPU0, GPU1],
        )
        self.snapshot = self.enterContext(
            patch.object(p3_budget, "_gpu_snapshot", return_value={GPU0: [], GPU1: []})
        )
        self.enterContext(patch.multiple(
            p3_budget, POLL_SECONDS=0.02, GPU_POLL_SECONDS=0.03, GPU_STOP_RESERVE_SECONDS=0.25,
            STOP_GRACE_SECONDS=0.08, FREE_FLOOR_BYTES=0,
        ))

    def ledger(self):
        return json.loads((self.suite / "budget.json").read_text())

    def budget(self, *, create=True):
        return closing(p3_budget.Budget(self.suite, self.approval, self.target, create=create))

    def assert_groups_ended(self, marker):
        pids = json.loads(marker.read_text())
        await_condition(lambda: not any(process_is_live(pid) for pid in pids),
                        f"managed process tree stayed alive: {pids}")
        return pids

    def test_gpu_budget_expiry_ends_the_whole_tree_and_prevents_new_starts(self):
        self.approval["gpu_seconds"] = 0.8
        marker = self.suite / "tree.json"
        with self.budget() as budget:
            with self.assertRaisesRegex(RuntimeError, r"(?i)gpu.*(budget|limit|time)"):
                budget.run(python_command(TREE_SCRIPT, marker, "wait"), gpus=(0,), label="expires")
            self.assert_groups_ended(marker)
            self.assertEqual(self.ledger()["status"], "stopped")
            self.assertGreater(self.ledger()["gpu_seconds_used"], 0)
            self.assertLessEqual(self.ledger()["gpu_seconds_used"], self.approval["gpu_seconds"])
            forbidden = self.suite / "forbidden"
            touch = "from pathlib import Path; import sys; Path(sys.argv[1]).touch()"
            with self.assertRaises(RuntimeError):
                budget.run(python_command(touch, forbidden), label="must-not-start")
            self.assertFalse(forbidden.exists())
        with self.assertRaises(RuntimeError):
            with self.budget(create=False) as reopened:
                reopened.check()

    def test_command_timeout_ends_the_whole_tree(self):
        marker = self.suite / "timed-tree.json"
        with self.budget() as budget:
            with self.assertRaises(subprocess.TimeoutExpired):
                budget.run(python_command(TREE_SCRIPT, marker, "wait"), timeout=0.5, label="timeout")
            self.assert_groups_ended(marker)
            self.assertEqual(self.ledger()["status"], "stopped")

    def test_concurrent_commands_charge_each_device_and_resume_does_not_reset(self):
        release = self.suite / "release"
        ready = [self.suite / f"ready-{gpu}" for gpu in range(2)]
        with self.budget() as budget, ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(budget.run, python_command(WAIT_FOR_RELEASE, ready[gpu], release),
                            gpus=(gpu,), label=f"gpu-{gpu}")
                for gpu in range(2)
            ]
            try:
                await_condition(lambda: all(marker.exists() for marker in ready),
                                "the two fake GPU commands did not overlap")
            finally:
                release.touch()
            results = [job.result(timeout=5) for job in jobs]
            self.assertEqual([result.returncode for result in results], [0, 0])
            elapsed = [result.budget_run["elapsed_s"] for result in results]
            charged = self.ledger()["gpu_seconds_used"]
            self.assertAlmostEqual(charged, sum(elapsed), places=6)
            self.assertGreater(charged, max(elapsed))
        with self.budget(create=False) as reopened:
            reopened.check()
            self.assertAlmostEqual(self.ledger()["gpu_seconds_used"], charged, places=6)
            result = reopened.run(python_command("pass"), label="cpu-only")
            self.assertEqual(result.returncode, 0)
            self.assertAlmostEqual(self.ledger()["gpu_seconds_used"], charged, places=6)
        self.approval["gpu_seconds"] += 5
        with self.assertRaises(RuntimeError):
            with self.budget(create=False) as reopened:
                reopened.check()

    def test_restart_rejects_an_unfinished_command_even_after_group_is_gone(self):
        marker = self.suite / "tree.json"
        with self.budget() as budget, ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(
                budget.run, python_command(TREE_SCRIPT, marker, "wait"), gpus=(0,), label="interrupted"
            )
            try:
                await_condition(marker.exists, "fake parent did not publish its child identity")
                unfinished = (self.suite / "budget.json").read_bytes()
            finally:
                budget.cancel("simulated supervisor interruption")
            with self.assertRaises(RuntimeError):
                job.result(timeout=5)
            self.assert_groups_ended(marker)
        (self.suite / "budget.json").write_bytes(unfinished)
        with self.assertRaises(RuntimeError):
            with self.budget(create=False) as reopened:
                reopened.check()

    def test_disk_stop_includes_target_growth_and_preserves_existing_artifacts(self):
        self.approval.update(disk_bytes=4 * MIB, disk_stop_bytes=MIB)
        baseline = self.target / "existing"
        baseline.write_bytes(b"x" * (2 * MIB))
        new_file = self.target / "growth"
        writer = """
import sys
import time
from pathlib import Path

Path(sys.argv[1]).write_bytes(b"x" * (2 * 2**20))
time.sleep(6)
"""
        with self.budget() as budget:
            budget.check()
            with self.assertRaisesRegex(RuntimeError, r"(?i)disk"):
                budget.run(python_command(writer, new_file), label="target-growth")
            result = self.ledger()
            self.assertEqual(result["status"], "stopped")
            self.assertGreaterEqual(result["disk_peak_bytes"], MIB)
        self.assertEqual(baseline.stat().st_size, 2 * MIB)
        self.assertGreater(new_file.stat().st_size, 0)

    def test_leader_exit_does_not_release_a_live_descendant(self):
        marker = self.suite / "tree.json"
        with self.budget() as budget:
            with self.assertRaisesRegex(RuntimeError, r"(?i)descendant"):
                budget.run(python_command(TREE_SCRIPT, marker, "exit"), gpus=(0,), label="abandoned")
            self.assert_groups_ended(marker)
            self.assertEqual(self.ledger()["status"], "stopped")

    def test_ledger_write_failure_does_not_leave_a_tree_active(self):
        marker = self.suite / "tree.json"
        with self.budget() as budget:
            save = budget._save

            def fail_after_spawn():
                if marker.exists():
                    raise OSError("simulated ledger write failure")
                save()

            with patch.object(budget, "_save", side_effect=fail_after_spawn):
                with self.assertRaisesRegex((OSError, RuntimeError), "simulated ledger write failure"):
                    budget.run(python_command(TREE_SCRIPT, marker, "wait"), gpus=(0,), label="write-failure")
                self.assert_groups_ended(marker)
                self.assertIn(self.ledger()["commands"][-1]["status"], {"starting", "running"})
        with self.assertRaises(RuntimeError):
            with self.budget(create=False) as reopened:
                reopened.check()

    def test_uuid_order_change_refuses_to_start(self):
        marker = self.suite / "tree.json"
        with self.budget() as budget:
            self.snapshot.return_value = {GPU1: [], GPU0: []}
            with self.assertRaisesRegex(RuntimeError, r"(?i)(uuid|identity)"):
                budget.run(python_command(TREE_SCRIPT, marker, "wait"), gpus=(0,), label="wrong-device")
            self.assertFalse(marker.exists())
            self.assertEqual(self.ledger()["status"], "stopped")

    def test_foreign_gpu_process_stops_only_the_managed_group(self):
        marker = self.suite / "tree.json"
        foreign = subprocess.Popen(python_command("import time; time.sleep(6)"), start_new_session=True)
        try:
            with self.budget() as budget, ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(
                    budget.run, python_command(TREE_SCRIPT, marker, "wait"), gpus=(0,), label="owned"
                )
                try:
                    await_condition(marker.exists, "fake parent did not publish its child identity")
                    self.snapshot.return_value = {GPU0: [foreign.pid], GPU1: []}
                    with self.assertRaisesRegex(RuntimeError, r"(?i)(foreign|external|gpu)"):
                        job.result(timeout=5)
                finally:
                    budget.cancel("test cleanup")
                self.assert_groups_ended(marker)
                self.assertIsNone(foreign.poll())
                self.assertEqual(self.ledger()["status"], "stopped")
        finally:
            if foreign.poll() is None:
                foreign.terminate()
            foreign.wait(timeout=2)


if __name__ == "__main__":
    unittest.main()
