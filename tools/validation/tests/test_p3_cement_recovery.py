"""Cement recovery accounting and process checks with no CUDA initialization."""
import copy
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/validation"))
import p3_budget as base
import p3_ett_recovery as ett
import p3_cement_recovery as recovery

GPUS = ["GPU-test-0", "GPU-test-1"]
FOREIGN = f"RuntimeError: foreign or unassigned GPU compute process: {GPUS[1]} pid=99999998"


class CementRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.suite = self.root / "ett"
        self.suite.mkdir()
        self.stage = self.root / "ett-cement-stage"
        self.stage.mkdir()
        self.target = self.root / "target/linux-cuda"
        self.target.mkdir(parents=True)
        self.info = dict(binary=str(self.suite / "bin/ferrots"), approval=dict(gpu_uuids=GPUS))
        self.write(self.suite / "suite.json", self.info)
        self.suite_sha = ett._sha((self.suite / "suite.json").read_bytes())
        self.release = dict(suite_path=str(self.suite), phase=recovery.PHASE, cement_runs=9,
            gpu_uuids=GPUS, evidence=dict(suite_sha256=self.suite_sha), gpu_seconds=1000,
            disk_bytes=128 * 2**20, disk_stop_bytes=96 * 2**20,
            suite_disk_baseline=base._tree_bytes(self.suite))
        self.write(self.stage / "release.json", self.release)
        self.snapshot = self.enterContext(patch.object(base, "_gpu_snapshot", return_value=dict.fromkeys(GPUS, [])))
        self.enterContext(patch.object(base, "FREE_FLOOR_BYTES", 0))
        self.owner = dict(phase=recovery.PHASE, status="failed", pid=99999990,
            started_utc="2026-12-03T00:00:00+00:00", ended_utc="2026-12-03T00:00:02+00:00",
            error=FOREIGN, suite_sha256=self.suite_sha)
        self.ledger = dict(format_version=1, approval=self.release,
            approval_sha256=ett._approval_digest(self.release), target_dir=str(self.target),
            target_baseline=base._tree_bytes(self.target), quality_root=str(self.root),
            quality_baseline=base._quality_bytes(self.root), created_at="created", updated_at="updated",
            status="stopped", reason=FOREIGN, gpu_seconds_used=3., disk_current_bytes=100,
            disk_peak_bytes=200, phase_disk_current_bytes=300, phase_disk_peak_bytes=400,
            commands=[self.row(0, 1.), self.row(1, 2.)])
        self.persist()

    def row(self, gpu, elapsed):
        return dict(command=["fake-training"], label=f"cement-{gpu}", status="stopped", returncode=-15,
            gpus=[gpu], gpu_uuids=[GPUS[gpu]], elapsed_s=elapsed, pid=99999991 + gpu,
            pgid=99999991 + gpu, start_ticks=1, started_at="started", ended_at="ended",
            termination_reason=FOREIGN)

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def persist(self):
        self.write(self.stage / "budget.json", self.ledger)
        self.write(self.stage / "executor.json", self.owner)

    def reopen(self):
        with (self.suite / "executor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return recovery.reopen(self.stage, self.release)

    def state(self):
        return json.loads((self.stage / "budget.json").read_bytes())

    def test_foreign_stop_archives_exact_bytes_and_preserves_release_and_phase_cost(self):
        before = {name: (self.stage / name).read_bytes() for name in ("budget.json", "executor.json", "release.json")}
        record = self.reopen()
        archive = self.stage / record["directory"]
        for name in ("budget.json", "executor.json"):
            self.assertEqual((archive / name).read_bytes(), before[name])
        self.assertEqual((self.stage / "release.json").read_bytes(), before["release.json"])
        after = self.state()
        for key, value in self.ledger.items():
            if key not in ("status", "reason", "updated_at"):
                self.assertEqual(after[key], value, key)
        self.assertEqual(recovery.validate_history(self.stage, self.release, after), {0, 1})
        self.assertEqual(after["status"], "ready")
        self.assertIsNone(after["reason"])

    def test_foreign_pid_is_never_signalled_and_busy_gpu_refuses_transition(self):
        before = (self.stage / "budget.json").read_bytes()
        self.snapshot.return_value = {GPUS[0]: [], GPUS[1]: [99999998]}
        with patch.object(os, "killpg") as kill, self.assertRaisesRegex(RuntimeError, "not idle"):
            self.reopen()
        kill.assert_not_called()
        self.assertEqual((self.stage / "budget.json").read_bytes(), before)

    def test_live_legacy_owner_and_owned_group_are_rejected(self):
        self.owner["pid"] = os.getpid()
        self.persist()
        with self.assertRaisesRegex(RuntimeError, "executor PID is still live"):
            self.reopen()
        self.owner["pid"] = 99999990
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
        try:
            self.ledger["commands"][0].update(pid=child.pid, pgid=child.pid,
                                             start_ticks=base._proc(child.pid)["start_ticks"])
            self.persist()
            with self.assertRaisesRegex(RuntimeError, "still has live members"):
                self.reopen()
            self.assertIsNone(child.poll())
        finally:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=3)

    def test_bounds_approval_and_snapshot_tampering_are_rejected(self):
        for field, value in (("phase_disk_peak_bytes", self.release["disk_stop_bytes"]),
                             ("termination_errors", ["kill failed"])):
            with self.subTest(field=field):
                saved = copy.deepcopy(self.ledger)
                self.ledger[field] = value
                self.persist()
                with self.assertRaises(RuntimeError):
                    self.reopen()
                self.ledger = saved
        self.persist()
        record = self.reopen()
        valid = self.state()
        for field, value in (("phase_disk_peak_bytes", 399), ("gpu_seconds_used", 0)):
            changed = copy.deepcopy(valid)
            changed[field] = value
            with self.assertRaises(RuntimeError):
                recovery.validate_history(self.stage, self.release, changed)
        changed = copy.deepcopy(valid)
        changed["commands"][0]["label"] = "rewritten"
        with self.assertRaisesRegex(RuntimeError, "provenance changed"):
            recovery.validate_history(self.stage, self.release, changed)
        path = self.stage / record["directory"] / "executor.json"
        path.chmod(0o600)
        path.write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "snapshot hash"):
            recovery.validate_history(self.stage, self.release, valid)

    def test_invalid_device_evidence_survives_post_matrix_stop_and_file_archival(self):
        row = self.row(0, .2)
        row.update(command=[self.info["binary"], "doctor", "--device", "cuda:9"],
                   label=recovery.INVALID_LABEL, status="finished", returncode=1,
                   gpus=[], gpu_uuids=[], termination_reason=None)
        self.ledger.update(commands=[row], gpu_seconds_used=0.)
        text = "requested_device: cuda:9\ndevice initialization failed\n"
        log = self.suite / (recovery.INVALID_LABEL + ".log")
        receipt = self.suite / (recovery.INVALID_LABEL + ".json")
        log.write_text(text)
        self.write(receipt, dict(command=row["command"], exit_code=1, output=text, expected_failure=True))
        self.persist()
        record = self.reopen()
        self.assertEqual(record["stopped_indexes"], [])
        log.unlink()
        receipt.unlink()
        self.assertEqual(recovery.validate_history(self.stage, self.release, self.state()), set())
        invalid = copy.deepcopy(self.state())
        invalid["commands"][0]["command"][-1] = "cuda:8"
        with self.assertRaises(RuntimeError):
            recovery.validate_history(self.stage, self.release, invalid)

    def test_raw_sigterm_and_repeated_zero_command_interruptions(self):
        self.ledger.update(commands=[], gpu_seconds_used=0., reason=ett.ERROR)
        self.owner["error"] = ett.ERROR
        self.persist()
        self.reopen()
        self.ledger = self.state()
        self.ledger.update(status="stopped", reason=FOREIGN)
        self.owner["error"] = FOREIGN
        self.persist()
        self.reopen()
        self.assertEqual(len(self.state()["recovery_history"]), 2)
        self.assertEqual(recovery.validate_history(self.stage, self.release, self.state()), set())

    def test_hard_reboot_requires_owner_boot_proof_and_charges_only_preboot_gap(self):
        old = dict(boot_id="10000000-0000-4000-8000-000000000001", wall_unix=1000.,
                   boottime_s=100., boot_started_unix=900.)
        new = dict(boot_id="20000000-0000-4000-8000-000000000002", wall_unix=1200.,
                   boottime_s=190., boot_started_unix=1010.)
        self.owner.update(status="running", error=None, ended_utc=None, process_start_ticks="1", boot_id=old["boot_id"])
        self.ledger.update(status="running", reason=None)
        for row in self.ledger["commands"]:
            row.update(status="running", returncode=None, ended_at=None, termination_reason=None)
        self.persist()
        with self.assertRaisesRegex(RuntimeError, "durable owner boot"):
            self.reopen()
        self.ledger["supervision_segments"] = [dict(clock=old, owner_pid=self.owner["pid"],
            owner_start_ticks=1, command_count=2, active_indexes=[0, 1], gpu_seconds_used=3.)]
        self.persist()
        with patch.object(ett, "_boot_clock", return_value=old), self.assertRaisesRegex(RuntimeError, "boot change"):
            self.reopen()
        with patch.object(ett, "_boot_clock", return_value=new):
            record = self.reopen()
        after = self.state()
        self.assertEqual(record["unobserved_gpu_seconds"], 24.)
        self.assertEqual(after["gpu_seconds_used"], 27.)
        self.assertTrue(all(row["status"] == ett.INTERRUPTED and row["returncode"] is None for row in after["commands"]))
        self.assertEqual([row["elapsed_s"] for row in after["commands"]], [1., 2.])
        self.assertEqual(recovery.validate_history(self.stage, self.release, after), {0, 1})

    def test_budget_multiple_inheritance_keeps_boot_and_combined_disk_accounting(self):
        (self.stage / "budget.json").unlink()
        with closing(recovery.CementRecoveryBudget(self.stage, self.release, self.target,
                                                   create=True, quality_root=self.root)) as budget:
            (self.suite / "new-checkpoint").write_bytes(b"x" * 65536)
            result = budget.run([sys.executable, "-c", "pass"], gpus=(0,), label="fake-gpu")
            self.assertEqual(result.returncode, 0)
            self.assertEqual(budget.state["supervision_segments"][-1]["command_count"], 1)
            self.assertGreaterEqual(budget.state["phase_disk_sample"]["main_suite_growth"]["file_bytes"], 65536)
            self.assertGreater(budget.state["phase_disk_current_bytes"], budget.state["disk_current_bytes"])


if __name__ == "__main__":
    unittest.main()
