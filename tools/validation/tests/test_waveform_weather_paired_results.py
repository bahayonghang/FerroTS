"""Weather formal result checks using synthetic outcome and RNG artifacts."""
import copy
import hashlib
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p1_acceptance import read_json, sha256, write_json
import waveform_weather_paired_results as weather


class Matrix(unittest.TestCase):
    def entries(self, rust_mse=1.019):
        return [dict(cell=dict(engine=engine, dataset="Weather", horizon=horizon, seed=seed),
                     result=dict(mse=rust_mse if engine == "rust" else 1.0, mae=0.5))
                for engine in ("python", "rust") for horizon in (96, 192, 336, 720) for seed in (2021, 2022, 2023)]

    def test_population_threshold_and_full_matrix(self):
        rows = self.entries()
        for row, mse in zip(rows[:3], (0.8, 1.0, 1.2)):
            row["result"]["mse"] = mse
        report = weather.compare_matrix(rows)
        self.assertEqual((report["coverage"], len(report["rows"]), report["ddof"]), (24, 8, 0))
        self.assertAlmostEqual(report["rows"][0]["threshold"], 2 * (0.08 / 3) ** 0.5)
        self.assertTrue(report["passed"])
        self.assertFalse(weather.compare_matrix(self.entries(1.021))["passed"])
        with self.assertRaisesRegex(ValueError, "23/24"):
            weather.compare_matrix(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            weather.compare_matrix(rows[:-1] + [rows[0]])

    def test_weather_window_origins_and_training_tails(self):
        expected = {96: (36696, 5175, 10444, 24), 192: (36600, 5079, 10348, 24),
                    336: (36456, 4935, 10204, 8), 720: (36072, 4551, 9820, 8)}
        for horizon, (ntrain, nval, ntest, tail) in expected.items():
            origins = weather._weather_origins(horizon)
            self.assertEqual(tuple(map(len, origins)), (ntrain, nval, ntest))
            self.assertEqual([part.start for part in origins], [96, 36887, 42157])
            self.assertEqual(ntrain % 32, tail)


class PythonEvidence(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.output = Path(scratch.name)
        horizon, channels, seed = 336, 21, 2022
        train, validation, testing = 36456, 4935, 10204
        self.counts = [train, validation, testing]
        self.source = dict(rust="b" * 64, python={"run_waveform_weather_paired.py": "e" * 64}, environment={"torch": "test"})
        self.cell = dict(engine="python", dataset="Weather", horizon=horizon, seed=seed, channels=channels,
                         uuid="GPU-test", device="cuda:0", counts=self.counts, data_sha256="a" * 64,
                         source_sha256=self.source["rust"], config_sha256="c" * 64, exporter_sha256="d" * 64)
        self.config = dict(data=dict(path="data/weather/weather.csv", protocol_id="custom-lsf-v1", sort="preserve",
                                    duplicates="preserve", input_columns=weather.COLUMNS, target_columns=weather.COLUMNS,
                                    split=dict(kind="rows", train_end=36887, validation_end=42157, test_end=52696)),
                           window=dict(lookback=96, horizon=horizon, gap=0, stride=1),
                           model=dict(name="waveform", levels=3, node_dim=40, width=32, top_k=6, layers=3, dropout=0.3))
        origins = (range(96, 36552), range(36887, 41822), range(42157, 52361))
        origin_hash = {name: hashlib.sha256(b"".join(struct.pack("<q", n) for n in values)).hexdigest()
                       for name, values in zip(("train", "validation", "test"), origins)}
        data = dict(name="Weather", path="data/weather/weather.csv", sha256=self.cell["data_sha256"], columns=weather.COLUMNS,
                    windows=self.counts, origins_sha256=origin_hash)
        model = {k: v for k, v in self.config["model"].items() if k != "name"}
        model.update(channels=channels, lookback=96, horizon=horizon)
        training = dict(epochs=100, max_steps=None, initial_lr=0.001, batch_size=32, patience=3, scheduler="type1",
                        beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0, seed=seed, drop_last=False,
                        checkpoint_history="all", selection="strict_validation_mse_decrease",
                        test_policy="once_after_training_from_best_checkpoint")
        write_json(self.output / "resolved-config.json", dict(data=data, model=model, training=training))
        evaluation = dict(windows=validation, samples=validation, elements=validation * horizon * channels,
                          batches=155, tail_batch_size=7, mse=1.0, mae=0.5)
        test = dict(windows=testing, samples=testing, elements=testing * horizon * channels, batches=319,
                    tail_batch_size=28, mse=1.0, mae=0.5, scale="standardized", test_passes=1, best_epoch=1,
                    test_seconds=1.0, checkpoint="checkpoints/epoch-001")
        write_json(self.output / "metrics.json", test)
        self.receipt = dict(purpose="formal_weather", status="completed", seed=seed, bounded=False, data=data, model=model,
                            training=training, source_hashes=self.source["python"], expected_data_sha256=data["sha256"],
                            expected_gpu_uuid=self.cell["uuid"], environment=dict(gpu_uuid="GPU-test", cuda_visible_devices="GPU-test",
                                device="cuda:0", dtype="float32", tf32=False, torch="test"), epochs_completed=4,
                            optimizer_steps=4 * 1140, best_epoch=1, best_validation_mse=1.0, stale_epochs=3,
                            stop_reason="patience", last_checkpoint="checkpoints/epoch-004", best_checkpoint="checkpoints/epoch-001",
                            metrics=test, checkpoint_seconds_by_epoch={str(i): 1.0 for i in range(1, 5)},
                            peak_allocated_bytes=100, peak_reserved_bytes=200, artifacts={})
        rng = self.output / "rng"
        rng.mkdir()
        (rng / "initial.safetensors").write_bytes(b"initial")
        write_json(rng / "post-init.json", dict(format_version=1, algorithm="mt19937-pytorch-cpu-v1", index=5, words=list(range(624))))
        order = b"".join(struct.pack("<Q", n) for n in range(train))
        masks = bytes(train * 252)
        hashes = dict(order_sha256=hashlib.sha256(order).hexdigest(), masks_sha256=hashlib.sha256(masks).hexdigest())
        identity = {k: self.cell[k] for k in ("source_sha256", "config_sha256", "exporter_sha256", "data_sha256")}
        identity["protocol"] = weather.PROTOCOL
        initial = dict(path=str(rng / "initial.safetensors"), sha256=sha256(rng / "initial.safetensors"))
        post_init = dict(path=str(rng / "post-init.json"), sha256=sha256(rng / "post-init.json"))
        plan = dict(format_version=1, dataset="Weather", horizon=horizon, seed=seed, train_windows=train, identity=identity,
                    initial=initial, post_init=post_init, epoch_orders={str(i): hashes["order_sha256"] for i in range(1, 101)},
                    first_epoch=hashes)
        self.plan_path = self.output / "plan.json"
        write_json(self.plan_path, plan)
        self.cell["rng_plan_sha256"] = sha256(self.plan_path)
        (self.output / "rng-plan.json").write_bytes(self.plan_path.read_bytes())
        self.receipt.update(paired_rng_plan_sha256=self.cell["rng_plan_sha256"], paired_rng_plan_path=str(self.plan_path),
                            paired_rng=dict(identity=identity, initial_sha256=initial["sha256"], post_init_sha256=post_init["sha256"],
                                            exporter_path=str(self.output / "exporter"), exporter_sha256=identity["exporter_sha256"],
                                            resume_supported=False, checkpoint_shuffle_rng="placeholder_not_used"))
        self.epochs = []
        for i, lr in enumerate((0.001, 0.001, 0.0005, 0.00025), 1):
            (rng / f"order-{i}.bin").write_bytes(order)
            (rng / f"masks-{i}.bin").write_bytes(masks)
            write_json(rng / f"export-{i}.json", dict(epoch=i, horizon=horizon, seed=seed, train_windows=train,
                next_forward_id=i * 1140, masks_bytes=len(masks), **hashes))
            self.epochs.append(dict(epoch=i, lr=lr, complete_training_epoch=True, train_windows=train, train_elements=train * horizon * channels,
                train_batches=1140, steps=i * 1140, train_tail_batch_size=8, train_mse=1.0, train_seconds=1.0, validation_seconds=1.0,
                validation=evaluation, first_forward_id=(i - 1) * 1140, next_forward_id=i * 1140, masks_bytes=len(masks), **hashes))
            relative = f"checkpoints/epoch-{i:03}"
            checkpoint = self.output / relative
            checkpoint.mkdir(parents=True)
            for name in ("model.safetensors", "state.pt"):
                (checkpoint / name).write_bytes(b"checkpoint")
            write_json(self.output / f"last-{i:03}.json", dict(epoch=i, path=relative))
        write_json(self.output / "best-001.json", dict(epoch=1, path="checkpoints/epoch-001", validation_mse=1.0))
        self.write_epochs()

    def write_epochs(self):
        write_json(self.output / "epochs.json", self.epochs)
        for i in range(1, 5):
            relative = f"checkpoints/epoch-{i:03}"
            checkpoint = self.output / relative
            write_json(checkpoint / "history.json", self.epochs[:i])
            files = {name: dict(bytes=(checkpoint / name).stat().st_size, sha256=sha256(checkpoint / name))
                     for name in ("model.safetensors", "state.pt", "history.json")}
            write_json(checkpoint / "manifest.json", dict(format_version=1, epoch=i, files=files))
            self.receipt["artifacts"].update({f"{relative}/{name}": record for name, record in files.items()})
        write_json(self.output / "receipt.json", self.receipt)

    def verify(self, config=None):
        return weather.verify_paired_cell("python", self.output, self.cell, config or self.config, self.source, self.plan_path)

    def test_complete_weather_python_run_with_c21_rng_and_b8_tail(self):
        result = self.verify()
        self.assertEqual((result["best_epoch"], result["epochs"], result["test_windows"], result["test_elements"]),
                         (1, 4, 10204, 10204 * 336 * 21))

    def test_rejects_mismatched_c21_mask_payload(self):
        artifact = self.output / "rng/masks-2.bin"
        with artifact.open("r+b") as stream:
            stream.truncate(36456 * 84)
        with self.assertRaisesRegex(ValueError, "mask payload differs at epoch 2"):
            self.verify()

    def test_rejects_shifted_forward_counter_and_reordered_columns(self):
        self.epochs[1]["first_forward_id"] += 1
        self.write_epochs()
        with self.assertRaisesRegex(ValueError, "RNG accounting differs at epoch 2"):
            self.verify()
        config = copy.deepcopy(self.config)
        config["data"]["input_columns"] = list(reversed(weather.COLUMNS))
        with self.assertRaisesRegex(ValueError, "unsupported formal Weather cell"):
            self.verify(config)


if __name__ == "__main__":
    unittest.main()
