"""Offline publication and argument gates; no model execution or CUDA launch."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/reference"))
import run_waveform as runner


class FormalArguments(unittest.TestCase):
    def command(self):
        return ["ett", "--dataset", "ETTh1", "--horizon", "96", "--seed", "2021",
                "--output", str(ROOT / "runs/test-formal"), "--device", "cuda:0",
                "--expected-gpu-uuid", "GPU-test", "--expected-data-sha256", "a" * 64]

    def test_formal_contract_and_rejected_scope(self):
        args = runner.parse_args(self.command())
        self.assertEqual((args.epochs, args.max_steps, args.seed), (100, None, 2021))
        for extra in (["--epochs", "3"], ["--max-steps", "1"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(self.command() + extra)
        for flag, value in (("--dataset", "Weather"), ("--horizon", "15"),
                            ("--device", "cpu"), ("--seed", "0"), ("--expected-data-sha256", "abc")):
            command = self.command()
            command[command.index(flag) + 1] = value
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(command)
        for flag in ("--seed", "--device", "--expected-gpu-uuid", "--expected-data-sha256"):
            command = self.command()
            start = command.index(flag)
            del command[start:start + 2]
            with self.subTest(missing=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(command)

    def test_development_limits_still_apply(self):
        args = runner.parse_args(["smoke", "--dataset", "Weather", "--horizon", "96",
                                  "--output", str(ROOT / "runs/test-smoke")])
        self.assertEqual((args.epochs, args.seed), (1, 2021))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(["smoke", "--dataset", "ETTh1", "--horizon", "96",
                               "--output", str(ROOT / "runs/test-smoke"), "--epochs", "100"])

    def test_wrong_data_identity_fails_before_cuda(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "attempt"
            args = runner.parse_args(self.command())
            args.output = output
            real_digest = runner.digest
            def digest_without_dataset(path):
                return "b" * 64 if Path(path).name == "ETTh1.csv" else real_digest(path)
            with patch.object(runner, "parse_args", return_value=args), \
                 patch.object(runner, "digest", side_effect=digest_without_dataset), \
                 patch.object(runner, "setup") as setup, \
                 self.assertRaisesRegex(ValueError, "data SHA256 mismatch"):
                runner.main()
            setup.assert_not_called()
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "failed")
            self.assertEqual(receipt["purpose"], "formal_ett")
            self.assertTrue((output / "error.log").is_file())


class AtomicPublication(unittest.TestCase):
    def test_failed_json_preserves_prior_value(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            runner.write_json(path, {"status": "running"})
            with self.assertRaises(ValueError):
                runner.write_json(path, {"loss": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"status": "running"})
            with patch.object(runner.os, "replace", side_effect=OSError("simulated publish failure")), \
                 self.assertRaisesRegex(OSError, "publish failure"):
                runner.write_json(path, {"status": "completed"})
            self.assertEqual(json.loads(path.read_text()), {"status": "running"})
            runner.write_json(path, {"status": "failed"})
            self.assertEqual(json.loads(path.read_text()), {"status": "failed"})

    def test_checkpoint_is_published_after_all_state_and_failure_preserved(self):
        model = SimpleNamespace(named_parameters=lambda: [])
        optimizer = SimpleNamespace(state_dict=lambda: {"state": {"moment": [1.0]}, "param_groups": [{"lr": .001}]})
        generator = runner.torch.Generator().manual_seed(2021)
        history = [{"epoch": 1, "validation": {"mse": 1.0}}]
        with TemporaryDirectory() as temporary, patch.object(runner.torch.cuda, "get_rng_state_all", return_value=[]):
            root = Path(temporary)
            directory = runner.checkpoint(root, model, optimizer, 1, 1, 1.0, 0, generator,
                                          histories=history, optimizer_steps=42)
            state = runner.torch.load(directory / "state.pt", weights_only=False)
            self.assertEqual(state["optimizer_steps"], 42)
            self.assertEqual(state["optimizer"], optimizer.state_dict())
            self.assertEqual(state["next_epoch"], 2)
            self.assertEqual(json.loads((directory / "history.json").read_text()), history)
            manifest = json.loads((directory / "manifest.json").read_text())
            for name, item in manifest["files"].items():
                self.assertEqual(runner.digest(directory / name), item["sha256"])
            self.assertEqual(json.loads((root / "best-001.json").read_text())["path"], "checkpoints/epoch-001")
            self.assertTrue((root / "last-001.json").exists())
            with self.assertRaises(FileExistsError):
                runner.checkpoint(root, model, optimizer, 1, 1, 1.0, 0, generator)
            with patch.object(runner.torch, "save", side_effect=OSError("simulated write failure")), \
                 self.assertRaisesRegex(OSError, "simulated"):
                runner.checkpoint(root, model, optimizer, 2, 1, 1.0, 1, generator)
            self.assertFalse((root / "checkpoints/epoch-002").exists())
            self.assertFalse((root / "last-002.json").exists())
            self.assertTrue((root / "checkpoints/.epoch-002.staging/model.safetensors").exists())
            self.assertTrue((root / "last-001.json").exists())


if __name__ == "__main__":
    unittest.main()
