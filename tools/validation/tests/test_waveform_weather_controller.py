import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import waveform_weather_paired as weather


class WeatherInitialFreezeRecoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.suite = Path(temporary.name)
        (self.suite / "rng").mkdir()
        self.path = self.suite / "budget.json"
        self.ledger = dict(approval=weather.APPROVAL, status="stopped", commands=[], gpu_seconds_used=0.0,
                           disk_peak_bytes=123, reason=f"foreign or unassigned GPU compute process: {weather.DEVICES[0]} pid=123")
        self.path.write_text(json.dumps(self.ledger))

    def test_idle_reopen_preserves_original_charge_and_stop(self):
        prior = self.path.read_bytes()
        with patch.object(weather, "_gpu_snapshot", return_value={uuid: [] for uuid in weather.DEVICES}):
            weather.reopen_unstarted(self.suite)
        reopened = json.loads(self.path.read_text())
        self.assertEqual(reopened["status"], "ready")
        self.assertEqual(reopened["disk_peak_bytes"], self.ledger["disk_peak_bytes"])
        record, = reopened["recovery_history"]
        self.assertEqual(Path(record["archived_budget"]).read_bytes(), prior)
        self.assertEqual(record["reason"], self.ledger["reason"])

    def test_rejects_live_foreign_process_or_prior_command(self):
        with patch.object(weather, "_gpu_snapshot", return_value=dict(zip(weather.DEVICES, ([123], []), strict=True))):
            with self.assertRaisesRegex(ValueError, "still occupied"):
                weather.reopen_unstarted(self.suite)
        self.assertEqual(json.loads(self.path.read_text()), self.ledger)
        self.ledger["commands"].append(dict(label="prior"))
        self.path.write_text(json.dumps(self.ledger))
        with self.assertRaisesRegex(ValueError, "before any command"):
            weather.reopen_unstarted(self.suite)
