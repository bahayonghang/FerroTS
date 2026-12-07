"""Exercise rejection boundaries and exclusive per-GPU matrix scheduling."""
import copy
import json
import os
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/validation"))
import p3_acceptance as p3


class InformerAcceptanceTests(unittest.TestCase):
    def test_freeze_requires_an_approval_for_this_ett_suite(self):
        self.assertEqual(p3.RERUN_FREE_BYTES, 100 * 2**30)
        suite = ROOT / "runs/p3-acceptance/test-approved-ett"
        record = dict(format_version=1, phase="ett", suite=str(suite.relative_to(ROOT)),
                      ett_runs=96, authorization="approved", gpu_seconds=396000,
                      disk_bytes=55*2**30, disk_stop_bytes=50*2**30, gpu_uuids=["GPU-0", "GPU-1"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "approval.json"
            path.write_text(json.dumps(record))
            self.assertEqual(p3.ett_approval(path, suite), record)
            for changes in (dict(phase="cement"), dict(ett_runs=105), dict(gpu_seconds=0),
                            dict(disk_stop_bytes=55*2**30), dict(gpu_uuids=["GPU-0", "GPU-0"])):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps(record | changes))
                    with self.assertRaises(ValueError):
                        p3.ett_approval(path, suite)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "does not cover"):
                p3.ett_approval(path, suite.with_name("different"))

    def test_resolved_profiles_allow_only_seed_and_device_overrides(self):
        for dataset, horizon in [("ETTh1", 96), ("ETTm1", 720), ("cement", 60)]:
            actual = tomllib.loads((ROOT / p3.config_path(dataset, horizon)).read_text())
            actual["train"].update(seed=2023, device="cuda:1")
            actual["train"].pop("drop_last")  # serde omits its false default.
            p3.validate_config(actual, dataset, horizon, 2023, "cuda:1")
            for section, key, value in [("train", "drop_last", True), ("train", "batch_size", 64),
                    ("model", "factor", 4), ("window", "gap", 1), ("data", "future_known_columns", ["OT"])]:
                changed = copy.deepcopy(actual)
                changed[section][key] = value
                with self.subTest(dataset=dataset, key=key), self.assertRaises(ValueError):
                    p3.validate_config(changed, dataset, horizon, 2023, "cuda:1")

    def test_gate_rejects_foreign_suite_and_verifies_command_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            suite = Path(folder)
            (suite / "suite.json").write_text("{}\n")
            p3.gate(suite, "quality", dict(passed=True, receipts=[{"token": 1}]))
            with patch.object(p3, "verify_receipt") as verify:
                self.assertTrue(p3.checked_gate(suite, {}, "quality")["passed"])
                verify.assert_called_once_with({"token": 1}, {}, suite)
            (suite / "suite.json").write_text('{"different":true}\n')
            with self.assertRaisesRegex(ValueError, "stale gate"):
                p3.checked_gate(suite, {}, "quality")

    def test_official_gpu1_is_measured_physically_and_visible_as_cuda0(self):
        cell = ("official", "ETTh1", 192, 2021)
        info = {"approval": {"gpu_uuids": ["GPU-0", "GPU-1"]},
                "source": {"source_sha256": "source"}, "inputs": {
                    str(ROOT / p3.config_path("ETTh1", 192)): {"sha256": "config"}}}
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(p3, "context"),
              patch.object(p3, "execute", side_effect=RuntimeError("stop after dispatch")) as execute):
            with self.assertRaisesRegex(RuntimeError, "stop after dispatch"):
                p3.run_cell(Path(folder), info, cell, "cuda:1", Mock())
        command = execute.call_args.args[3]
        self.assertEqual(command[command.index("--gpu") + 1], "0")
        self.assertEqual(execute.call_args.kwargs["gpus"], (1,))
        self.assertEqual(execute.call_args.kwargs["cuda_visible_devices"], "GPU-1")
        self.assertTrue(execute.call_args.kwargs["observe"])

    def test_isolated_visibility_is_bound_to_the_child_environment_and_receipt(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-0,GPU-1"):
            suite = Path(folder)
            (suite / "suite.json").write_text("{}")
            info = {"approval": {"gpu_uuids": ["GPU-0", "GPU-1"]},
                    "source": {"source_sha256": "source"}}
            budget = Mock()
            budget.run.return_value = Mock(returncode=0, budget_run={})
            receipt, _ = p3.execute(suite, info, "isolation", ["example"], budget,
                                    gpus=(1,), cuda_visible_devices="GPU-1")
            self.assertEqual(budget.run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-0,GPU-1")
            self.assertEqual(receipt["cuda_visible_devices"], "GPU-1")
            with self.assertRaisesRegex(ValueError, "differs from the reservation"):
                p3.execute(suite, info, "wrong-uuid", ["example"], budget, gpus=(1,), cuda_visible_devices="GPU-0")
            budget.run.assert_called_once()

    def test_scheduler_executes_cells_once_with_one_job_per_gpu(self):
        active, seen, lock = set(), [], threading.Lock()
        def execute(suite, info, cell, device, budget):
            with lock:
                self.assertNotIn(device, active)
                active.add(device)
            time.sleep(0.001)
            with lock:
                seen.append(cell)
                active.remove(device)
        cells = p3.matrix() + p3.matrix(cement=True)
        self.assertEqual(len(set(cells)), 105)
        budget = Mock()
        with patch.object(p3, "run_cell", side_effect=execute):
            p3.run_matrix(None, {"devices": ["cuda:0", "cuda:1"]}, cells, budget)
        self.assertCountEqual(seen, cells)
        budget.cancel.assert_not_called()

    def test_failed_worker_prevents_remaining_matrix_from_launching(self):
        cells = p3.matrix()
        invoked = []
        def fail(suite, info, cell, device, budget):
            invoked.append(cell)
            raise ValueError("retained command failure")
        budget = Mock()
        with patch.object(p3, "run_cell", side_effect=fail), self.assertRaisesRegex(ValueError, "retained command"):
            p3.run_matrix(None, {"devices": ["cuda:0", "cuda:1"]}, cells, budget)
        self.assertLessEqual(len(invoked), 2)
        self.assertGreaterEqual(budget.cancel.call_count, 1)

    def test_run_records_ett_result_without_dispatching_cement(self):
        for passed in (True, False):
            with self.subTest(passed=passed), tempfile.TemporaryDirectory() as folder:
                suite = Path(folder)
                (suite / "suite.json").write_text("{}")
                info = {"approval_file_sha256": "test", "approval": {},
                        "environment": {"physical_gpus": [], "official_cuda_scope": p3.OFFICIAL_CUDA_SCOPE}}
                d4 = {"passed": passed, "rows": [{"passed": passed}] * 32}

                def reports(directory, _info, _rows, *, docs_dir):
                    self.assertEqual(docs_dir, suite / "reports")
                    (directory / "d4.json").write_text(json.dumps(d4))
                    (directory / "performance.json").write_text("{}")
                    return {"d4": d4}

                with (patch.dict(os.environ, CARGO_TARGET_DIR=folder),
                      patch.object(p3, "context", return_value=(suite, info)),
                      patch.object(p3, "require_environment"),
                      patch.object(p3, "gpu_inventory", return_value=[]),
                      patch.object(p3, "Budget") as budget,
                      patch.object(p3, "checked_gate"),
                      patch.object(p3, "quality"),
                      patch.object(p3, "data_gate"),
                      patch.object(p3, "run_cell") as first_cell,
                      patch.object(p3, "run_matrix") as run_matrix,
                      patch.object(p3, "entries", return_value=[{}] * 96),
                      patch("p3_reports.write_reports", side_effect=reports)):
                    if passed:
                        p3.run(suite)
                    else:
                        with self.assertRaisesRegex(ValueError, "D4 failed"):
                            p3.run(suite)
                    first_cell.assert_called_once_with(suite, info, p3.GPU1_FIRST_CELL, "cuda:1", budget.return_value)
                    remaining = [cell for cell in p3.matrix() if cell != p3.GPU1_FIRST_CELL]
                    run_matrix.assert_called_once_with(suite, info, remaining, budget.return_value)
                final = p3.read_json(suite / "ett-final.json")
                self.assertEqual((final["passed"], final["ett_runs"], final["cement_runs"]), (passed, 96, 0))
                self.assertEqual(final["d4_passed"], 32 if passed else 0)
                self.assertFalse((suite / "final.json").exists())


if __name__ == "__main__":
    unittest.main()
