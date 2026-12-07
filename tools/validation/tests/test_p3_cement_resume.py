"""Offline cement ledger isolation and native continuation evidence checks."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p3_cement_resume as cement


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CementResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name).resolve()
        self.suite, self.stage = root / "suite", root / "suite-cement-stage"
        self.cell = ("rust", "cement", 15, 2021)
        self.info = dict(binary=str(self.suite / "bin/ferrots"), approval=dict(gpu_uuids=["GPU-zero", "GPU-one"]))
        write(self.suite / "suite.json", self.info)
        self.release = dict(suite_path=str(self.suite), phase="cement_and_finalization", cement_runs=9,
                            gpu_uuids=self.info["approval"]["gpu_uuids"],
                            evidence=dict(suite_sha256=cement.p3.sha256(self.suite / "suite.json")))
        write(self.stage / "release.json", self.release)
        self.run = self.suite / "rust/rust-cement-h15-s2021-original"
        self.generation = self.run / "checkpoints/generation-5-42-123"
        self.chain = [dict(run=str(self.run), generation=str(self.generation), manifest_sha256="manifest")]
        self.command = [self.info["binary"], "train", "--config", cement.p3.config_path("cement", 15),
                        "--seed", "2021", "--device", "cuda:0", "--cache-dir", str(self.suite / "cache"),
                        "--output-root", str(self.run.parent), "--run-id", self.run.name]
        self.original = self.row(self.command, "rust-cement-h15-s2021-train", 42, status="stopped")
        self.ledger = dict(approval=self.release, commands=[self.original])
        write(self.stage / "budget.json", self.ledger)
        # Deliberately incompatible ETT ledger proves this adapter never selects it.
        write(self.suite / "budget.json", dict(commands=[], approval="ETT-only"))

    @staticmethod
    def row(command, label, pid, status="finished"):
        return dict(command=command, label=label, pid=pid, pgid=pid, start_ticks=pid * 10,
                    status=status, returncode=0 if status == "finished" else -15,
                    gpus=[0], gpu_uuids=["GPU-zero"],
                    observed_compute_by_gpu={"GPU-zero": dict(uuid="GPU-zero", pgid=pid, pid=pid)})

    def test_historical_original_uses_explicit_cement_stage(self):
        history = cement._execution_history(self.suite, self.info, self.cell, self.chain, "cuda:0", self.stage)
        self.assertEqual(history, [dict(index=0, command=self.original)])
        with self.assertRaisesRegex(ValueError, "sibling stage"):
            cement._execution_history(self.suite, self.info, self.cell, self.chain, "cuda:0", self.suite)

    def test_native_rebound_path_and_process_identity_survive_repeat_resume(self):
        native = str(self.suite / "rust/rebind-a/checkpoints/generation-5-42-123")
        child = dict(run=str(self.suite / "rust/continuation-child"),
                     generation=str(self.suite / "rust/continuation-child/checkpoints/generation-6-43-124"),
                     native_checkpoint=native)
        resumed = self.row([self.info["binary"], "resume", "--checkpoint", native],
                           "rust-cement-h15-s2021-resume", 43, status="stopped")
        self.ledger["commands"].append(resumed)
        write(self.stage / "budget.json", self.ledger)
        history = cement._execution_history(self.suite, self.info, self.cell, self.chain + [child], "cuda:0", self.stage)
        self.assertEqual(history[1], dict(index=1, command=resumed))
        self.ledger["commands"][1]["command"][-1] = str(self.generation)
        write(self.stage / "budget.json", self.ledger)
        with self.assertRaisesRegex(ValueError, "unique historical command"):
            cement._execution_history(self.suite, self.info, self.cell, self.chain + [child], "cuda:0", self.stage)

    def test_historical_gpu_ownership_mismatch_rejects(self):
        self.ledger["commands"][0]["observed_compute_by_gpu"]["GPU-zero"]["pgid"] = 99
        write(self.stage / "budget.json", self.ledger)
        with self.assertRaisesRegex(ValueError, "GPU identity"):
            cement._execution_history(self.suite, self.info, self.cell, self.chain, "cuda:0", self.stage)

    def test_successful_receipt_requires_exact_cumulative_stage_row(self):
        row = self.row(["native", "evaluate"], "evaluate", 44)
        self.ledger["commands"].append(row)
        write(self.stage / "budget.json", self.ledger)
        entry = dict(receipts=[dict(budget=copy.deepcopy(row))])
        cement._stage_receipts(entry, self.stage, self.suite, self.info)
        entry["receipts"][0]["budget"]["start_ticks"] += 1
        with self.assertRaisesRegex(ValueError, "cumulative stage ledger"):
            cement._stage_receipts(entry, self.stage, self.suite, self.info)

    def test_release_cannot_relabel_another_suite(self):
        self.ledger["approval"] = dict(self.release, suite_path="/another/suite")
        write(self.stage / "budget.json", self.ledger)
        with self.assertRaisesRegex(ValueError, "release or ledger"):
            cement._stage_ledger(self.stage, self.suite, self.info)

    def test_only_cement_cells_and_original_device_can_run(self):
        with self.assertRaisesRegex(ValueError, "cement matrix"):
            cement.candidate(self.suite, self.info, ("rust", "ETTh2", 96, 2021))
        with self.assertRaisesRegex(ValueError, "original physical GPU"):
            cement.run_cell(self.suite, self.info, self.cell, "cuda:1", SimpleNamespace(suite=self.stage),
                            candidate=dict(device="cuda:0"))

    def test_fresh_run_delegates_without_publishing_entries(self):
        row = dict(identity=dict(engine="rust", dataset="cement", horizon=15, seed=2021))
        budget = SimpleNamespace(suite=self.stage)
        with patch.object(cement.rust, "run_cell", return_value=row) as native, \
                patch.object(cement, "verify_entry") as verify:
            self.assertIs(cement.run_cell(self.suite, self.info, self.cell, "cuda:0", budget), row)
        native.assert_called_once_with(self.suite, self.info, self.cell, "cuda:0", budget)
        verify.assert_called_once_with(row, self.suite, self.info, self.stage)
        self.assertFalse((self.suite / "entries").exists())

    def test_complete_checkpoint_resumes_without_train_and_keeps_measured_prefix(self):
        epoch = dict(epoch=1, training_windows=100, train_seconds=10., validation_seconds=2.,
                     steady_windows=68, steady_seconds=6., checkpoint_seconds=.2)
        write(self.generation / "manifest.json", {})
        self.chain[0].update(manifest_sha256=cement.p3.sha256(self.generation / "manifest.json"),
                             state=dict(phase="complete", epochs=[epoch]))
        (self.run / "performance.jsonl").write_text(json.dumps(epoch) + "\n")
        output = self.suite / "rust/continuation-new"
        output.mkdir()
        (output / "performance.jsonl").write_text("")
        summary = dict(run_dir=str(output), epochs=[epoch])
        completed = self.chain + [dict(run=str(output), state=dict(phase="complete", epochs=[epoch]))]
        candidate = dict(run=str(self.run), generation=str(self.generation), device="cuda:0", chain=self.chain)
        budget = SimpleNamespace(suite=self.stage, check=Mock())
        receipt = dict(command=[self.info["binary"], "resume", "--checkpoint", str(self.generation)])
        with patch.object(cement.p3, "context"), patch.object(cement, "_chain", side_effect=[self.chain, completed]), \
                patch.object(cement, "_validate_chain", return_value="cuda:0"), \
                patch.object(cement.rebind, "prepare", return_value=self.generation), \
                patch.object(cement.p3, "execute", return_value=(receipt, json.dumps(summary))) as execute, \
                patch.object(cement.p3, "bundle_at", return_value=output / "checkpoints/final"), \
                patch.object(cement, "_evaluate", return_value=(dict(command=["evaluate"]), "{}")), \
                patch.object(cement, "_identity", return_value={}), patch.object(cement, "verify_entry"):
            entry = cement.run_cell(self.suite, self.info, self.cell, "cuda:0", budget, candidate)
        self.assertEqual(execute.call_args.args[3], receipt["command"])
        self.assertEqual(entry["receipts"][0], receipt)
        self.assertEqual(entry["cement_resume"]["stage_ledger"], str(self.stage / "budget.json"))
        self.assertEqual(entry["cement_resume"]["historical_commands"], [dict(index=0, command=self.original)])
        self.assertEqual((output / "performance-native.jsonl").read_text(), "")
        self.assertEqual(json.loads((output / "performance.jsonl").read_text()), epoch)
        self.assertTrue((output / "cement-resume-lineage.json").is_file())
        self.assertFalse((self.suite / "entries").exists())


if __name__ == "__main__":
    unittest.main()
