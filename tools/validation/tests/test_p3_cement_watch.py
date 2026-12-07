"""Exercise GPU-idle timing and retry limits without starting training."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p3_cement_watch as watch


class IdleTests(unittest.TestCase):
    def test_compute_process_restarts_idle_window(self):
        now = 0
        events = []

        def delay(seconds):
            nonlocal now
            now += seconds

        with (patch.object(watch.time, "monotonic", side_effect=lambda: now),
              patch.object(watch.time, "sleep", side_effect=delay),
              patch.object(watch.budget, "_gpu_snapshot", side_effect=lambda: {"GPU-0": [313] if now == 30 else []})):
            watch.wait_for_idle(["GPU-0"], events.append)
        self.assertEqual(now, 95)
        self.assertEqual(events, [{}, {"GPU-0": [313]}, {}])

    def test_persistent_occupancy_times_out(self):
        now = 0

        def delay(seconds):
            nonlocal now
            now += seconds

        with (patch.object(watch, "IDLE_WAIT_LIMIT_SECONDS", 10),
              patch.object(watch.time, "monotonic", side_effect=lambda: now),
              patch.object(watch.time, "sleep", side_effect=delay),
              patch.object(watch.budget, "_gpu_snapshot", return_value={"GPU-0": [313]})):
            with self.assertRaises(TimeoutError):
                watch.wait_for_idle(["GPU-0"], lambda _busy: None)


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.release = {"gpu_uuids": ["GPU-0"]}
        self.write("executor.json", {"pid": 101, "status": "failed"})
        self.write("budget.json", {"status": "stopped", "reason": "foreign compute"})

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def test_retries_an_external_stop_with_progress(self):
        def run(_suite, log):
            if log.name == "attempt-01.log":
                return 1
            self.write("cement-final.json", {"passed": True})
            return 0

        with (patch.object(watch, "wait_for_idle") as wait,
              patch.object(watch, "run_controller", side_effect=run),
              patch.object(watch, "stopped_by_foreign", return_value=True),
              patch.object(watch, "progress", side_effect=[(6, 0, 40), (6, 0, 60), (6, 0, 60)])):
            self.assertEqual(watch.supervise(self.root, None, self.root, self.release, self.root), 0)
        self.assertEqual(wait.call_count, 2)
        self.assertTrue(json.loads((self.root / "attempt-01-stop.json").read_text())["retry"])

    def test_two_stalls_end_supervision(self):
        with (patch.object(watch, "wait_for_idle"),
              patch.object(watch, "run_controller", return_value=1) as run,
              patch.object(watch, "stopped_by_foreign", return_value=True),
              patch.object(watch, "progress", return_value=(6, 0, 40))):
            self.assertEqual(watch.supervise(self.root, None, self.root, self.release, self.root), 1)
        self.assertEqual(run.call_count, 2)
        self.assertFalse(json.loads((self.root / "attempt-02-stop.json").read_text())["retry"])

    def test_retry_limit_applies_even_when_each_attempt_makes_progress(self):
        with (patch.object(watch, "wait_for_idle"),
              patch.object(watch, "run_controller", return_value=1) as run,
              patch.object(watch, "stopped_by_foreign", return_value=True),
              patch.object(watch, "progress", side_effect=[(6, 0, step) for step in range(8)])):
            self.assertEqual(watch.supervise(self.root, None, self.root, self.release, self.root), 1)
        self.assertEqual(run.call_count, 4)
        self.assertFalse(json.loads((self.root / "attempt-04-stop.json").read_text())["retry"])

    def test_untouched_owner_or_different_failure_is_not_retryable(self):
        prior = {"pid": 101, "status": "failed"}
        self.assertFalse(watch.stopped_by_foreign(self.root, self.release, prior))
        self.write("executor.json", {"pid": 102, "status": "failed"})
        self.assertFalse(watch.stopped_by_foreign(self.root, self.release, prior))

    def test_startup_stop_is_retryable_and_preserves_the_raw_ledger(self):
        reason = "foreign or unassigned GPU compute process: GPU-0 pid=313"
        release = dict(self.release, evidence={"suite_sha256": "suite"})
        ledger = dict(status="stopped", reason=reason, commands=[], approval=release,
                      gpu_seconds_used=123.5)
        owner = dict(pid=102, phase=watch.recovery.PHASE, status="failed", ended_utc="now",
                     suite_sha256="suite", error="RuntimeError: " + reason)
        self.write("budget.json", ledger)
        self.write("executor.json", owner)
        budget_before = (self.root / "budget.json").read_bytes()
        owner_before = (self.root / "executor.json").read_bytes()
        archive = self.root / "startup-stop"
        with (patch.object(watch.recovery, "_context", return_value=(self.root, self.root, {}, "release")),
              patch.object(watch.recovery, "_history", return_value=(set(), set()))):
            self.assertTrue(watch.stopped_by_foreign(self.root, release, {"pid": 101}))
            watch.normalize_startup_stop(self.root, self.root, release, archive)
        self.assertEqual((archive / "budget.json").read_bytes(), budget_before)
        self.assertEqual((archive / "executor.json").read_bytes(), owner_before)
        self.assertEqual((self.root / "executor.json").read_bytes(), owner_before)
        self.assertEqual(json.loads((self.root / "budget.json").read_text()),
                         dict(ledger, reason=owner["error"]))

    def test_unprefixed_reason_does_not_rewrite_a_stopped_command(self):
        reason = "foreign or unassigned GPU compute process: GPU-0 pid=313"
        release = dict(self.release, evidence={"suite_sha256": "suite"})
        self.write("budget.json", dict(status="stopped", reason=reason, approval=release,
                      commands=[dict(status="stopped", termination_reason=reason)]))
        self.write("executor.json", dict(pid=102, phase=watch.recovery.PHASE, status="failed", ended_utc="now",
                     suite_sha256="suite", error="RuntimeError: " + reason))
        archive = self.root / "unverified-stop"
        with (patch.object(watch.recovery, "_context", return_value=(self.root, self.root, {}, "release")),
              patch.object(watch.recovery, "_history", return_value=(set(), set()))):
            self.assertFalse(watch.stopped_by_foreign(self.root, release, {"pid": 101}))
            with self.assertRaises(RuntimeError):
                watch.normalize_startup_stop(self.root, self.root, release, archive)
        self.assertFalse(archive.exists())


if __name__ == "__main__":
    unittest.main()
