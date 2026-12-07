"""Test frozen ETT continuation scheduling and publication without CUDA."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/validation"))
import p3_ett_continue as continuation


class EttContinueTests(unittest.TestCase):
    def setUp(self):
        self.suite = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.budget = Mock()
        self.info = {"devices": ["cuda:0", "cuda:1"], "approval": {"gpu_uuids": ["GPU-0", "GPU-1"]}}
        self.enterContext(patch.object(continuation, "print", create=True))

    def entry_path(self, cell):
        return self.suite / "entries" / (continuation.p3.key_for(*cell) + ".json")

    def test_reuses_accepted_cells_and_runs_pinned_checkpoints_before_shared_work(self):
        accepted = ("rust", "ETTh1", 96, 2021)
        rust_pinned = ("rust", "ETTh2", 96, 2021)
        official_pinned = ("official", "ETTh2", 96, 2022)
        rust_shared = ("rust", "ETTh2", 192, 2021)
        official_shared = ("official", "ETTh2", 192, 2021)
        cells = [accepted, rust_shared, official_shared, rust_pinned, official_pinned]
        old_path = self.entry_path(accepted)
        old_path.parent.mkdir()
        old_bytes = b'{"cell":["rust","ETTh1",96,2021], "preexisting":true}\n'
        old_path.write_bytes(old_bytes)
        plan = self.suite / "resume-assignments" / (continuation.p3.key_for(*official_pinned) + ".json")
        continuation.atomic_json(plan, {"device": "cuda:0"})
        checkpoint = {"device": "cuda:1", "gpu_uuid": "GPU-1"}
        lock = threading.Lock()
        dispatched, verified, published = [], [], []
        replace = continuation.os.replace

        def run_cell(suite, info, cell, device, budget, candidate=None):
            self.assertEqual((suite, info, budget), (self.suite, self.info, self.budget))
            with lock:
                dispatched.append((cell, device, candidate))
            return {"cell": list(cell), "device": device}

        def verify(entry, suite, info):
            cell = tuple(entry["cell"])
            self.assertEqual((suite, info), (self.suite, self.info))
            if cell != accepted:
                self.assertFalse(self.entry_path(cell).exists())
            with lock:
                verified.append(cell)

        def replace_entry(temporary, destination):
            entry = json.loads(temporary.read_text())
            cell = tuple(entry["cell"])
            self.assertEqual(Path(destination), self.entry_path(cell))
            self.assertEqual(temporary.parent, destination.parent)
            self.assertFalse(destination.exists())
            with lock:
                self.assertIn(cell, verified)
                published.append(cell)
            return replace(temporary, destination)

        with (patch.object(continuation.rust, "candidate", side_effect=lambda _s, _i, cell:
                           checkpoint if cell == rust_pinned else None) as find,
              patch.object(continuation.rust, "run_cell", side_effect=run_cell),
              patch.object(continuation, "run_official", side_effect=run_cell),
              patch.object(continuation, "verify_entry", side_effect=verify),
              patch.object(continuation.os, "replace", side_effect=replace_entry)):
            continuation.run_matrix(self.suite, self.info, cells, self.budget)

        self.assertCountEqual([call.args[2] for call in find.call_args_list], [rust_pinned, rust_shared])
        self.assertCountEqual([cell for cell, _, _ in dispatched], cells[1:])
        by_device = {device: [cell for cell, current, _ in dispatched if current == device]
                     for device in self.info["devices"]}
        self.assertEqual(by_device["cuda:0"][0], official_pinned)
        self.assertEqual(by_device["cuda:1"][0], rust_pinned)
        self.assertIn((rust_pinned, "cuda:1", checkpoint), dispatched)
        self.assertEqual(verified[0], accepted)
        self.assertCountEqual(verified, cells)
        self.assertCountEqual(published, cells[1:])
        self.assertEqual(old_path.read_bytes(), old_bytes)
        self.assertFalse(list(old_path.parent.glob("*.pending")))
        self.budget.cancel.assert_not_called()

    def test_invalid_checkpoint_device_stops_before_dispatch(self):
        cell = ("rust", "ETTh1", 96, 2021)
        with (patch.object(continuation.rust, "candidate", return_value={"device": "cuda:2"}),
              patch.object(continuation.rust, "run_cell") as dispatch,
              self.assertRaisesRegex(ValueError, "checkpoint GPU is outside the frozen mapping")):
            continuation.run_matrix(self.suite, self.info, [cell], self.budget)
        dispatch.assert_not_called()
        self.budget.check.assert_not_called()
        self.assertFalse(self.entry_path(cell).exists())

    def test_verification_failure_keeps_earlier_entry_and_does_not_publish_or_dispatch_more(self):
        self.info["devices"] = ["cuda:0"]
        cells = [("official", "ETTh1", 96, seed) for seed in (2021, 2022, 2023)]

        def run_cell(_suite, _info, cell, _device, _budget):
            return {"cell": list(cell)}

        def verify(entry, _suite, _info):
            if tuple(entry["cell"]) == cells[1]:
                raise ValueError("output identity differs")

        with (patch.object(continuation, "run_official", side_effect=run_cell) as dispatch,
              patch.object(continuation, "verify_entry", side_effect=verify),
              self.assertRaisesRegex(ValueError, "output identity differs")):
            continuation.run_matrix(self.suite, self.info, cells, self.budget)
        self.assertEqual([call.args[2] for call in dispatch.call_args_list], cells[:2])
        self.assertEqual(json.loads(self.entry_path(cells[0]).read_text()), {"cell": list(cells[0])})
        self.assertFalse(self.entry_path(cells[1]).exists())
        self.assertFalse(self.entry_path(cells[2]).exists())
        self.budget.cancel.assert_called()


if __name__ == "__main__":
    unittest.main()
