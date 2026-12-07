"""Recovery metadata and publication tests; no model training or CUDA work."""
import ast
from contextlib import chdir
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/reference"))
import p2_observer
import run_informer_resumable as runner


class StateHolder:
    def __init__(self, value):
        self.value = value

    def state_dict(self):
        return self.value

    def load_state_dict(self, value, **kwargs):
        self.value = value


class OfficialResumeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        context = chdir(self.folder.name)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        Path("best").mkdir()
        self.experiment = SimpleNamespace(model=StateHolder({"weight": torch.tensor([1., 2.])}),
            device="cuda:0", _resume_runtime={"fixture": "same"},
            args=SimpleNamespace(use_amp=False, itr=1, num_workers=0, use_multi_gpu=False, gpu=0,
                is_training=1, task_name="long_term_forecast", train_epochs=6))
        self.optimizer = StateHolder({"moment": torch.tensor([3., 4.]), "lr": 0.001})
        self.early = SimpleNamespace(early_stop=False, counter=2, best_score=-1.2)
        self.loaders = [SimpleNamespace(generator=None, sampler=SimpleNamespace(generator=None))] * 3
        for name, value in (("device_count", 1), ("synchronize", None), ("get_rng_state_all", [torch.tensor([8], dtype=torch.uint8)]),
                ("set_rng_state_all", None)):
            patcher = patch.object(torch.cuda, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(runner, "runtime_identity", return_value={"fixture": "same"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def save(self, epoch=2):
        Path("stdout.log").write_bytes(b"committed epochs\n")
        Path("performance.jsonl").write_bytes(b'{"epoch":2}\n')
        Path("best/checkpoint.pth").write_bytes(b"selected best")
        runner.commit_state(self.experiment, self.optimizer, self.early, "best", epoch)

    def test_restores_full_state_and_rolls_back_uncommitted_outputs(self):
        self.save()
        expected_random = (random.random(), np.random.random(), torch.rand(2))
        self.experiment.model.value = {}
        self.optimizer.value = {}
        self.early.counter = 99
        Path("stdout.log").write_bytes(b"committed plus partial epoch")
        Path("performance.jsonl").write_bytes(b"partial performance")
        Path("best/checkpoint.pth").write_bytes(b"uncommitted best")
        epoch = runner.begin_state(self.experiment, self.optimizer, self.early, "best", self.loaders)
        self.assertEqual(epoch, 2)
        self.assertEqual(self.early.counter, 2)
        self.assertEqual(self.optimizer.value["lr"], .001)
        torch.testing.assert_close(self.experiment.model.value["weight"], torch.tensor([1., 2.]))
        torch.testing.assert_close(self.optimizer.value["moment"], torch.tensor([3., 4.]))
        self.assertEqual(Path("best/checkpoint.pth").read_bytes(), b"selected best")
        self.assertEqual(Path("stdout.log").read_bytes(), b"committed epochs\n")
        self.assertEqual(Path("performance.jsonl").read_bytes(), b'{"epoch":2}\n')
        self.assertEqual(random.random(), expected_random[0])
        self.assertEqual(np.random.random(), expected_random[1])
        torch.testing.assert_close(torch.rand(2), expected_random[2], rtol=0, atol=0)
        torch.cuda.set_rng_state_all.assert_called_once()

    def test_failed_publication_keeps_last_committed_state(self):
        self.save()
        before = Path("resume-state/current.json").read_bytes()
        with patch.object(runner, "atomic_json", side_effect=OSError("injected power loss")):
            with self.assertRaises(OSError):
                runner.commit_state(self.experiment, self.optimizer, self.early, "best", 3)
        self.assertEqual(Path("resume-state/current.json").read_bytes(), before)
        self.assertEqual(runner.read_state(Path("resume-state"))[0]["next_epoch"], 2)
        runner.commit_state(self.experiment, self.optimizer, self.early, "best", 3)
        self.assertEqual(len(list(Path("resume-state").glob("generation-*"))), 1)

    def test_corrupt_latest_refuses_fallback(self):
        self.save()
        pointer = json.loads(Path("resume-state/current.json").read_text())
        payload = Path("resume-state") / pointer["generation"] / "state.pt"
        payload.write_bytes(payload.read_bytes() + b"damage")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            runner.begin_state(self.experiment, self.optimizer, self.early, "best", self.loaders)

    def test_changed_runtime_rejects_before_model_mutation(self):
        self.save()
        self.experiment.model.value = {"untouched": True}
        with patch.object(runner, "runtime_identity", return_value={"fixture": "changed"}):
            with self.assertRaisesRegex(ValueError, "identity changed"):
                runner.begin_state(self.experiment, self.optimizer, self.early, "best", self.loaders)
        self.assertEqual(self.experiment.model.value, {"untouched": True})

    def test_early_stop_skips_training_on_restore(self):
        self.early.early_stop = True
        self.save()
        self.assertEqual(runner.begin_state(self.experiment, self.optimizer, self.early, "best", self.loaders), 6)

    def test_initial_state_and_missing_pointer_fail_closed(self):
        self.assertEqual(runner.begin_state(self.experiment, self.optimizer, self.early, "best", self.loaders), 0)
        Path("resume-state/current.json").unlink()
        with self.assertRaisesRegex(ValueError, "pointer missing"):
            runner.begin_state(self.experiment, self.optimizer, self.early, "best", self.loaders)

    def test_pinned_train_and_bootstrap_anchors_compile(self):
        source = (runner.base.UPSTREAM / "exp/exp_long_term_forecasting.py").read_text()
        tree = ast.parse(source)
        method = next(node for cls in tree.body if isinstance(cls, ast.ClassDef)
            for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "train")
        lines = source.splitlines(keepends=True)
        method_source = "".join(lines[method.lineno - 1:method.end_lineno])
        modified = runner.instrument(p2_observer.instrument(method_source))
        import textwrap
        compile(textwrap.dedent(modified), "test-instrumentation", "exec")
        compile(runner.bootstrap(), "test-bootstrap", "exec")
        self.assertEqual(modified.count("_resume_commit("), 2)
        with self.assertRaisesRegex(ValueError, "anchor changed"):
            runner.instrument("unexpected upstream source")

    def test_child_inherits_budget_process_group(self):
        process = SimpleNamespace(wait=lambda: 0)
        with patch.object(runner.subprocess, "Popen", return_value=process) as launch:
            self.assertEqual(runner.run_locked(Path.cwd(), [], {"seed": 2023}), 0)
        self.assertNotIn("start_new_session", launch.call_args.kwargs)
        self.assertNotIn("process_group", launch.call_args.kwargs)

    def test_completed_replay_archives_exports_and_requires_finished_training(self):
        self.experiment._resume_runtime["args"] = {"train_epochs": 6}
        self.save(epoch=6)
        Path("results").mkdir()
        Path("results/pred.npy").write_bytes(b"preserved predictions")
        runner.atomic_json(Path("receipt.json"), dict(status="completed", artifacts={}, elapsed_seconds=1))
        process = SimpleNamespace(wait=lambda: 0)
        with patch.object(runner.subprocess, "Popen", return_value=process):
            self.assertEqual(runner.run_locked(Path.cwd(), [], {"seed": 2023}, replay_completed=True), 0)
        archived = list(Path("resume-segments").glob("*/results/pred.npy"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_bytes(), b"preserved predictions")
        self.assertFalse(Path("results").exists())

    def test_initial_directory_crash_can_recover_but_legacy_output_cannot(self):
        root = Path.cwd()
        output = root / "runs/output"
        output.mkdir(parents=True)
        (output / "resume.lock").touch()
        sha = runner.base.UPSTREAMS["Time-Series-Library"][1]
        with patch.object(runner.base, "ROOT", root), \
                patch.object(runner.base, "git", side_effect=lambda *a, **kw: sha if a[0] == "rev-parse" else ""), \
                patch.object(runner.base, "prepare", return_value=([], root / "data.csv")), \
                patch.object(runner, "identity", return_value={"seed": 2023}), \
                patch.object(runner, "run_locked", return_value=0):
            self.assertEqual(runner.run(2023, [], output), 0)
            (output / "resume-identity.json").unlink()
            (output / "checkpoint.pth").write_bytes(b"legacy")
            with self.assertRaisesRegex(ValueError, "legacy output"):
                runner.run(2023, [], output)


if __name__ == "__main__":
    unittest.main()
