from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from waveform_ett import APPROVAL, DEVICES
from waveform_ett_recover import verify_stop


class WaveformEttRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.reason = f"RuntimeError: foreign or unassigned GPU compute process: {DEVICES[0]} pid=10"
        self.devices = {gpu: [] for gpu in DEVICES}
        self.failed = dict(status="stopped", returncode=-15, elapsed_s=4., gpus=[1], pgid=25,
                           start_ticks=123, started_at="previous", termination_reason=self.reason)
        self.ledger = dict(status="stopped", reason=self.reason, approval=deepcopy(APPROVAL),
                           disk_peak_bytes=100, gpu_seconds_used=7., commands=[
                               dict(status="finished", returncode=0, elapsed_s=3., gpus=[0]), self.failed])

    def test_only_unpublished_interruption_is_recoverable(self):
        self.assertEqual(verify_stop(self.ledger, APPROVAL, self.devices), [self.failed])
        self.ledger["recovery_history"] = [{"stopped": [self.failed]}]
        with self.assertRaisesRegex(ValueError, "no new safely stopped"):
            verify_stop(self.ledger, APPROVAL, self.devices)

    def test_rejects_active_device_or_incomplete_accounting(self):
        self.devices[DEVICES[0]].append(10)
        with self.assertRaisesRegex(ValueError, "ownership differ"):
            verify_stop(self.ledger, APPROVAL, self.devices)
        self.devices[DEVICES[0]].clear()
        self.ledger["gpu_seconds_used"] = 4.
        with self.assertRaisesRegex(ValueError, "accounting is unsettled"):
            verify_stop(self.ledger, APPROVAL, self.devices)

    def test_does_not_restart_after_budget_stop(self):
        self.ledger["reason"] = "early disk stop reached"
        with self.assertRaisesRegex(ValueError, "settled foreign-GPU interruption"):
            verify_stop(self.ledger, APPROVAL, self.devices)


if __name__ == "__main__":
    unittest.main()
