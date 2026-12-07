"""Exercise restart dispatch without GPU devices or a live stage ledger."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p3_cement_continue as controller


class CementDispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.suite = Path(self.temp.name) / "suite"
        self.stage = Path(self.temp.name) / "stage"
        self.entries = self.suite / "entries"
        self.entries.mkdir(parents=True)

    def test_accepted_cell_reused_and_inflight_cells_keep_checkpoint_gpu(self):
        cells = [("rust", "cement", 15, seed) for seed in (2021, 2022, 2023)]
        ready = self.entries / "rust-cement-h15-s2023.json"
        ready.write_text('{"already_accepted": true}\n')
        checkpoints = {cells[0]: {"device": "cuda:1"}, cells[1]: {"device": "cuda:0"}}
        budget = Mock()
        info = {"devices": ("cuda:0", "cuda:1")}
        with (patch.object(controller.p3, "matrix", return_value=cells),
              patch.object(controller.rust, "candidate", side_effect=lambda _s, _i, cell: checkpoints[cell]) as candidate,
              patch.object(controller.rust, "run_cell", return_value={"exit_code": 0}) as run,
              patch.object(controller.rust, "verify_entry") as verify):
            controller.run_matrix(self.suite, info, self.stage, budget)
        dispatched = {args[2]: (args[3], args[5]) for args, _ in run.call_args_list}
        self.assertEqual(dispatched, {cell: (checkpoint["device"], checkpoint)
                                      for cell, checkpoint in checkpoints.items()})
        self.assertEqual(candidate.call_count, 2)
        verify.assert_any_call({"already_accepted": True}, self.suite, info, self.stage)
        self.assertEqual(ready.read_text(), '{"already_accepted": true}\n')
        self.assertEqual(len(list(self.entries.glob("*.json"))), 3)

    def test_partial_quality_preserved_before_replaying_frozen_quality_gate(self):
        raw = self.suite / "final-quality-invalid-device.log"
        raw.write_bytes(b"partial diagnostic")
        controller.preserve_uncommitted_quality(self.suite, self.stage)
        (archived,) = self.stage.glob("interrupted-final-quality/*/final-quality-invalid-device.log")
        self.assertEqual(archived.read_bytes(), b"partial diagnostic")
        self.assertFalse(raw.exists())
        raw.write_bytes(b"committed diagnostic")
        (self.suite / "final-quality.json").write_text('{"passed": true}')
        controller.preserve_uncommitted_quality(self.suite, self.stage)
        self.assertEqual(raw.read_bytes(), b"committed diagnostic")
