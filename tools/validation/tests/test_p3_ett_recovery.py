"""Review-controlled ETT recovery with local subprocesses and simulated GPU queries."""
import copy
import json
import os
import signal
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
import p3_acceptance as p3
import p3_budget
import p3_ett_recovery as recovery


GPU = "GPU-test-0"
SIGTERM_STOP = "KeyboardInterrupt: received signal 15"
DISPATCH_STOP = "ETT dispatch stopped: " + SIGTERM_STOP


class EttRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.suite = self.root / "suite"
        self.suite.mkdir()
        self.target = self.root / "cargo-build"
        self.target.mkdir()
        self.budget_path = self.suite / "budget.json"
        self.owner_path = self.suite / "executor.json"
        self.approval = dict(gpu_seconds=1000, disk_bytes=64 * 2**20, disk_stop_bytes=32 * 2**20,
                             gpu_uuids=[GPU])
        self.info = dict(approval=self.approval, approval_file_sha256="frozen-approval",
                         environment={"physical_gpus": [{"uuid": GPU}],
                                      "official_cuda_scope": p3.OFFICIAL_CUDA_SCOPE})
        self.gpu_snapshot = self.enterContext(
            patch.object(p3_budget, "_gpu_snapshot", return_value={GPU: []})
        )
        self.enterContext(patch.multiple(p3_budget, POLL_SECONDS=0.01, GPU_POLL_SECONDS=0.03,
                                         FREE_FLOOR_BYTES=0, STOP_GRACE_SECONDS=0.1))
        p3.write_json(self.suite / "suite.json", self.info)

    def budget(self, *, create=False):
        return closing(p3_budget.Budget(self.suite, self.approval, self.target, create=create,
                                        quality_root=self.root))

    def write_owner(self, **changes):
        process = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            owner = p3_budget._proc(process.pid)
        finally:
            process.wait(timeout=3)
        record = dict(pid=process.pid, process_start_ticks=str(owner["start_ticks"]), phase="ett",
                      started_utc="2026-12-02T01:00:00+00:00", ended_utc="2026-12-02T02:00:00+00:00",
                      status="failed", error=SIGTERM_STOP, suite_sha256=p3.sha256(self.suite / "suite.json"))
        p3.write_json(self.owner_path, record | changes)

    def settle_sigterm(self):
        marker = self.suite / "training-started"
        training = "from pathlib import Path; import sys, time; Path(sys.argv[1]).touch(); time.sleep(5)"
        with self.budget(create=True) as budget, ThreadPoolExecutor(max_workers=1) as pool:
            receipt = budget.run([sys.executable, "-c", "pass"], gpus=(0,), label="finished-cell")
            self.assertEqual(receipt.returncode, 0)
            job = pool.submit(budget.run, [sys.executable, "-c", training, str(marker)],
                              gpus=(0,), label="interrupted-cell")
            try:
                deadline = time.monotonic() + 3
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(marker.exists())
            finally:
                budget.cancel(DISPATCH_STOP)
            with self.assertRaises(RuntimeError):
                job.result(timeout=3)
        self.write_owner()

    def reopen(self):
        with (patch.object(p3, "context", return_value=(self.suite, self.info)),
              patch.dict(os.environ, CARGO_TARGET_DIR=str(self.target))):
            return recovery.reopen(self.suite)

    def assert_reopen_refused(self, reason):
        ledger_before = self.budget_path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, reason):
            self.reopen()
        self.assertEqual(self.budget_path.read_bytes(), ledger_before)
        self.assertFalse((self.suite / "recoveries").exists())

    def test_settled_sigterm_archives_exact_receipts_and_preserves_charges(self):
        self.settle_sigterm()
        before_bytes = self.budget_path.read_bytes()
        before = json.loads(before_bytes)
        owner_bytes = self.owner_path.read_bytes()

        record = self.reopen()

        archive = self.suite / record["directory"]
        self.assertTrue(archive.is_relative_to(self.suite / "recoveries"))
        self.assertEqual((archive / "budget.json").read_bytes(), before_bytes)
        self.assertEqual((archive / "executor.json").read_bytes(), owner_bytes)
        self.assertEqual(record["stopped_indexes"], [1])
        self.assertEqual(record["command_count"], 2)
        after = p3.read_json(self.budget_path)
        self.assertEqual(after["status"], "ready")
        self.assertIsNone(after["reason"])
        self.assertGreater(after["gpu_seconds_used"], 0)
        for key in ("gpu_seconds_used", "commands", "approval", "approval_sha256", "target_baseline",
                    "quality_baseline"):
            self.assertEqual(after[key], before[key], key)
        self.assertGreaterEqual(after["disk_peak_bytes"], before["disk_peak_bytes"])
        self.assertEqual(recovery.validate_recovery_history(self.suite, after), {1})
        with self.budget() as budget:
            outcome = budget.run([sys.executable, "-c", "pass"], gpus=(0,), label="resumed-cell")
        self.assertEqual(outcome.returncode, 0)
        resumed = p3.read_json(self.budget_path)
        self.assertEqual(resumed["commands"][:2], before["commands"])
        self.assertGreater(resumed["gpu_seconds_used"], after["gpu_seconds_used"])

    def test_unattended_or_unsettled_stop_is_refused(self):
        self.settle_sigterm()
        original = p3.read_json(self.budget_path)
        for case, reason in (("no settled executor", "hard reboot has no durable boot segment"),
                             ("unfinished command", "hard reboot lacks an unfinished bound executor"),
                             ("non-signal stop", "only a settled SIGTERM or recorded foreign GPU stop")):
            with self.subTest(case=case):
                state = copy.deepcopy(original)
                self.write_owner()
                if case == "no settled executor":
                    self.write_owner(status="running", ended_utc=None)
                elif case == "unfinished command":
                    state["commands"].append(dict(status="running", returncode=None,
                                                  elapsed_s=0, gpus=[], gpu_uuids=[]))
                else:
                    state["reason"] = "foreign or unassigned GPU compute process"
                p3.write_json(self.budget_path, state)
                self.assert_reopen_refused(reason)

    def test_a_live_descendant_of_the_old_group_blocks_recovery(self):
        self.settle_sigterm()
        marker = self.root / "descendant.pid"
        spawn = (
            "import subprocess, sys; from pathlib import Path; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)']); "
            "Path(sys.argv[1]).write_text(str(child.pid))"
        )
        leader = subprocess.Popen([sys.executable, "-c", spawn, str(marker)], start_new_session=True)
        try:
            identity = p3_budget._proc(leader.pid)
            self.assertEqual(leader.wait(timeout=3), 0)
            self.assertIsNone(p3_budget._proc(leader.pid))
            child = int(marker.read_text())
            self.assertEqual(p3_budget._proc(child)["pgid"], leader.pid)
            state = p3.read_json(self.budget_path)
            state["commands"][-1].update(pid=leader.pid, pgid=leader.pid,
                                         start_ticks=identity["start_ticks"])
            p3.write_json(self.budget_path, state)
            self.assert_reopen_refused("still has live members")
            self.assertIn(child, p3_budget._members(leader.pid))
        finally:
            if p3_budget._members(leader.pid):
                os.killpg(leader.pid, signal.SIGKILL)
            leader.wait(timeout=3)

    def test_hard_reboot_preserves_observed_time_and_debits_unobserved_gpu_time(self):
        self.settle_sigterm()
        old_clock = dict(boot_id="10000000-0000-4000-8000-000000000001", wall_unix=1000,
                         boottime_s=100, boot_started_unix=900)
        self.write_owner(status="running", ended_utc=None, error=None, boot_id=old_clock["boot_id"])
        owner = p3.read_json(self.owner_path)
        before = p3.read_json(self.budget_path)
        before.update(status="running", reason=None)
        observed = before["commands"][1]
        observed.update(status="running", returncode=None, ended_at=None, termination_reason=None)
        before["supervision_segments"] = [dict(
            clock=old_clock, owner_pid=owner["pid"], owner_start_ticks=int(owner["process_start_ticks"]),
            command_count=2, active_indexes=[1], gpu_seconds_used=before["gpu_seconds_used"],
        )]
        p3.write_json(self.budget_path, before)
        archived_bytes = self.budget_path.read_bytes()
        new_clock = dict(boot_id="20000000-0000-4000-8000-000000000002", wall_unix=1018,
                         boottime_s=8, boot_started_unix=1010)
        with patch.object(recovery, "_boot_clock", return_value=old_clock):
            self.assert_reopen_refused("boot change or bounded non-regressing time evidence is missing")
        too_late = new_clock | {"wall_unix": 2008, "boot_started_unix": 2000}
        with patch.object(recovery, "_boot_clock", return_value=too_late):
            self.assert_reopen_refused("unobserved reboot interval exceeds the remaining approved GPU budget")
        with patch.object(recovery, "_boot_clock", return_value=new_clock):
            record = self.reopen()

        self.assertEqual((record["kind"], record["stopped_indexes"]), ("hard_reboot", [1]))
        self.assertEqual(record["unobserved_wall_seconds_upper_bound"], 12)
        self.assertEqual(record["unobserved_gpu_seconds"], 12)
        self.assertEqual((self.suite / record["directory"] / "budget.json").read_bytes(), archived_bytes)
        after = p3.read_json(self.budget_path)
        self.assertEqual(after["gpu_seconds_used"], before["gpu_seconds_used"] + 12)
        self.assertEqual(after["commands"][0], before["commands"][0])
        interrupted = after["commands"][1]
        self.assertEqual(interrupted["status"], "interrupted_unobserved")
        self.assertIsNone(interrupted["returncode"])
        for field in ("elapsed_s", "pid", "pgid", "start_ticks", "gpus"):
            self.assertEqual(interrupted[field], observed[field], field)
        self.assertEqual(recovery.validate_recovery_history(self.suite, after), {1})

    def test_exhausted_approval_or_foreign_gpu_blocks_recovery(self):
        self.settle_sigterm()
        original = p3.read_json(self.budget_path)
        gpu_exhausted = copy.deepcopy(original)
        gpu_exhausted["gpu_seconds_used"] = self.approval["gpu_seconds"]
        gpu_exhausted["commands"][-1]["elapsed_s"] = (
            self.approval["gpu_seconds"] - gpu_exhausted["commands"][0]["elapsed_s"]
        )
        disk_exhausted = original | {"disk_peak_bytes": self.approval["disk_bytes"]}
        for name, state in (("GPU", gpu_exhausted), ("disk", disk_exhausted)):
            with self.subTest(budget=name):
                p3.write_json(self.budget_path, state)
                self.assert_reopen_refused("original ETT budget is exhausted")
        p3.write_json(self.budget_path, original)
        foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"],
                                   start_new_session=True)
        try:
            self.gpu_snapshot.return_value = {GPU: [foreign.pid]}
            self.assert_reopen_refused("approved physical GPUs are not idle")
            self.assertIsNone(foreign.poll())
        finally:
            if foreign.poll() is None:
                foreign.terminate()
            foreign.wait(timeout=3)

    def test_recovery_history_rejects_rewritten_commands_or_archive(self):
        self.settle_sigterm()
        record = self.reopen()
        original = p3.read_json(self.budget_path)
        changed = copy.deepcopy(original)
        changed["commands"][0]["label"] = "modified"
        with self.assertRaisesRegex(RuntimeError, "recovery command prefix"):
            recovery.validate_recovery_history(self.suite, changed)
        with self.assertRaisesRegex(RuntimeError, "cumulative GPU counter differs"):
            recovery.validate_recovery_history(self.suite, original | {"gpu_seconds_used": 0})
        archive = self.suite / record["directory"] / "budget.json"
        archive.chmod(0o600)  # Deliberately corrupt this temporary read-only evidence.
        archive.write_bytes(archive.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "snapshot hash or suite identity differs"):
            recovery.validate_recovery_history(self.suite, original)


if __name__ == "__main__":
    unittest.main()
