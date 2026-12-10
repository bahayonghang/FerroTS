"""Offline paired RNG decoding, identity and exporter contract tests."""
import hashlib
import io
import json
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/reference"))
import run_waveform_weather_paired as runner
import numpy as np
import torch


def masks_for(windows):
    packed, decoded = [], []
    for start in range(0, windows, runner.BATCH):
        batch = min(runner.BATCH, windows - start)
        for length in runner.BANDS:
            shape = (batch, 21, length)
            mask = (np.arange(np.prod(shape)) % 3 == 0).astype(np.uint8).reshape(shape)
            packed.append(np.packbits(mask.flatten(), bitorder="little").tobytes())
            decoded.append(mask)
    return b"".join(packed), decoded


class ReplayTests(unittest.TestCase):
    def test_weather_train_tails_and_exact_epoch_bytes(self):
        for windows, tail in ((36696, 24), (36600, 24), (36456, 8), (36072, 8)):
            self.assertEqual((windows - 1) % 32 + 1, tail)
            self.assertEqual(runner.mask_bytes(windows), windows * 21 * sum(runner.BANDS) // 8)
        for tail in (24, 8):
            with self.subTest(tail=tail), TemporaryDirectory() as directory:
                path = Path(directory) / "masks.bin"
                packed, masks = masks_for(32 + tail)
                path.write_bytes(packed)
                replay = runner.DropoutReplay(path, 32 + tail, 2)
                for mask in masks:
                    result = replay.apply(torch.ones(tuple(mask.shape)), 0.30, True)
                    torch.testing.assert_close(result, torch.from_numpy(mask) * (1 / 0.7), rtol=0, atol=0)
                replay.finish()
                self.assertEqual(replay.next_forward_id, 4)
                self.assertEqual(replay.offset, len(packed))

    def test_little_bits_tail_and_full_forward_counter(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "masks.bin"
            packed, masks = masks_for(33)
            path.write_bytes(packed)
            replay = runner.DropoutReplay(path, 33, 3)
            self.assertEqual(replay.first_forward_id, 4)
            with self.assertRaisesRegex(ValueError, "fully consumed"):
                replay.finish()
            for mask in masks:
                value = replay.apply(torch.ones(tuple(mask.shape)), 0.30, True)
                torch.testing.assert_close(value, torch.from_numpy(mask) * (1 / 0.7), rtol=0, atol=0)
            replay.finish()
            self.assertEqual((replay.offset, replay.next_forward_id), (len(packed), 6))
            with self.assertRaisesRegex(ValueError, "site or tail"):
                replay.apply(torch.ones((1, 21, 12)), 0.30, True)

    def test_wrong_tail_site_padding_and_truncation_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "masks.bin"
            packed, _ = masks_for(1)
            path.write_bytes(packed[:-1])
            with self.assertRaisesRegex(ValueError, "schedule length"):
                runner.DropoutReplay(path, 1, 1)
            path.write_bytes(packed)
            replay = runner.DropoutReplay(path, 1, 1)
            with self.assertRaisesRegex(ValueError, "site or tail"):
                replay.apply(torch.ones((2, 21, 12)), 0.30, True)
            with self.assertRaisesRegex(ValueError, "site or tail"):
                replay.apply(torch.ones((1, 21, 24)), 0.30, True)
            altered = bytearray(packed)
            altered[31] |= 0x80  # The first B1 band has 252 bits, four zero padding bits.
            path.write_bytes(altered)
            replay = runner.DropoutReplay(path, 1, 1)
            with self.assertRaisesRegex(ValueError, "padding bits"):
                replay.apply(torch.ones((1, 21, 12)), 0.30, True)


class PlanAndExportTests(unittest.TestCase):
    def fixture(self, root):
        inputs = root / "inputs"
        inputs.mkdir()
        initial, post, exporter = (inputs / name for name in ("initial", "post-init.json", "exporter"))
        initial.write_bytes(b"initial weights")
        post.write_text('{"rng":"post-init"}')
        exporter.write_bytes(b"exporter fixture")
        order = np.array([1, 0, 2], dtype="<u8").tobytes()
        masks, _ = masks_for(3)
        order_hash, mask_hash = (hashlib.sha256(value).hexdigest() for value in (order, masks))
        plan = dict(format_version=1, dataset="Weather", horizon=96, seed=2021, train_windows=3,
                    identity=dict(exporter_sha256=runner.digest(exporter), data_sha256="a" * 64,
                                  config_sha256="b" * 64, source_sha256="c" * 64,
                                  protocol="custom-lsf-v1-weather-paired-rng-v1"),
                    initial=dict(path=str(initial), sha256=runner.digest(initial)),
                    post_init=dict(path=str(post), sha256=runner.digest(post)),
                    first_epoch=dict(order_sha256=order_hash, masks_sha256=mask_hash),
                    epoch_orders={str(i): order_hash for i in range(1, 101)})
        plan_path = inputs / "plan.json"
        plan_path.write_text(json.dumps(plan))
        args = SimpleNamespace(dataset="Weather", horizon=96, seed=2021, rng_plan=plan_path,
                               expected_rng_plan_sha256=runner.digest(plan_path),
                               exporter=exporter, expected_data_sha256="a" * 64)
        output = root / "attempt"
        output.mkdir()
        return args, plan, output, order, masks

    def test_plan_and_export_hashes_and_metadata(self):
        with TemporaryDirectory() as directory:
            args, plan, output, order, masks = self.fixture(Path(directory))
            self.assertEqual(runner.load_plan(args, output), plan)
            self.assertEqual(runner.digest(output / "rng-plan.json"), args.expected_rng_plan_sha256)
            def export(command, **kwargs):
                self.assertEqual(command[1:], ["epoch", str(output / "rng"), "96", "3", "2021", "1"])
                (output / "rng/order-1.bin").write_bytes(order)
                (output / "rng/masks-1.bin").write_bytes(masks)
                metadata = dict(epoch=1, horizon=96, seed=2021, train_windows=3, next_forward_id=1,
                                masks_bytes=len(masks), **plan["first_epoch"])
                return SimpleNamespace(returncode=0, stdout=json.dumps(metadata))
            with patch.object(runner.subprocess, "run", side_effect=export):
                actual, masks_path, evidence = runner.export_epoch(args, output, plan, 1)
            self.assertEqual(actual.tolist(), [1, 0, 2])
            self.assertEqual(masks_path.read_bytes(), masks)
            self.assertEqual(evidence["masks_sha256"], plan["first_epoch"]["masks_sha256"])
            self.assertEqual(json.loads((output / "rng/export-1.json").read_text())["next_forward_id"], 1)
            with self.assertRaises(FileExistsError):
                runner.export_epoch(args, output, plan, 1)

    def test_frozen_plan_and_source_rejection(self):
        for corruption in ("plan_hash", "exporter", "initial", "orders", "ett_protocol"):
            with self.subTest(corruption=corruption), TemporaryDirectory() as directory:
                args, plan, output, _, _ = self.fixture(Path(directory))
                if corruption == "plan_hash":
                    args.expected_rng_plan_sha256 = "0" * 64
                elif corruption == "exporter":
                    args.exporter.write_bytes(b"changed")
                elif corruption == "initial":
                    Path(plan["initial"]["path"]).write_bytes(b"changed")
                else:
                    if corruption == "orders":
                        del plan["epoch_orders"]["100"]
                    else:
                        plan["identity"]["protocol"] = "ett-lsf-v1-paired-rng-v1"
                    args.rng_plan.write_text(json.dumps(plan))
                    args.expected_rng_plan_sha256 = runner.digest(args.rng_plan)
                with self.assertRaises(ValueError):
                    runner.load_plan(args, output)

    def test_bad_export_order_or_metadata_rejected(self):
        for corruption in ("permutation", "order_hash", "masks_hash", "metadata"):
            with self.subTest(corruption=corruption), TemporaryDirectory() as directory:
                args, plan, output, order, masks = self.fixture(Path(directory))
                runner.load_plan(args, output)
                def export(command, **kwargs):
                    actual_order, actual_masks = order, masks
                    if corruption == "permutation":
                        actual_order = np.array([0, 0, 2], dtype="<u8").tobytes()
                    if corruption == "order_hash":
                        actual_order = np.array([0, 1, 2], dtype="<u8").tobytes()
                    if corruption == "masks_hash":
                        actual_masks = bytes([masks[0] ^ 1]) + masks[1:]
                    (output / "rng/order-1.bin").write_bytes(actual_order)
                    (output / "rng/masks-1.bin").write_bytes(actual_masks)
                    metadata = dict(epoch=1, horizon=96, seed=2021, train_windows=3,
                                    next_forward_id=2 if corruption == "metadata" else 1,
                                    masks_bytes=len(masks), **plan["first_epoch"])
                    return SimpleNamespace(returncode=0, stdout=json.dumps(metadata))
                with patch.object(runner.subprocess, "run", side_effect=export), self.assertRaises(ValueError):
                    runner.export_epoch(args, output, plan, 1)
                self.assertTrue((output / "rng/export-1.log").exists())
                self.assertFalse((output / "rng/export-1.json").exists())

    def test_cli_cannot_override_formal_schedule(self):
        command = ["--dataset", "Weather", "--horizon", "96", "--seed", "2021",
                   "--output", str(ROOT / "runs/weather-paired-cli-test"), "--device", "cuda:0",
                   "--expected-gpu-uuid", "GPU-test", "--expected-data-sha256", "a" * 64,
                   "--rng-plan", "/tmp/plan.json", "--expected-rng-plan-sha256", "b" * 64,
                   "--exporter", "/tmp/exporter"]
        self.assertEqual(runner.parse_args(command).horizon, 96)
        wrong_dataset = command.copy()
        wrong_dataset[wrong_dataset.index("--dataset") + 1] = "ETTh1"
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(wrong_dataset)
        for option in ("--epochs", "--max-steps", "--resume"):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(command + [option, "1"])


if __name__ == "__main__":
    unittest.main()
