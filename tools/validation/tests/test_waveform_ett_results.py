"""Offline fixtures for the formal WaveForM result gate."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import waveform_ett_results as results


class Matrix(unittest.TestCase):
    def entries(self, rust_mse=1.02):
        return [dict(cell=dict(engine=engine, dataset=name, horizon=horizon, seed=seed),
                     result=dict(mse=rust_mse if engine == "rust" else 1., mae=.5))
                for engine in results.ENGINES for name in results.DATASETS
                for horizon in results.HORIZONS for seed in results.SEEDS]

    def test_all_cells_and_population_threshold(self):
        rows = self.entries()
        for row, value in zip(rows[48:51], (0.8, 1., 1.2)):
            row["result"]["mse"] = value
        report = results.compare_matrix(rows)
        self.assertEqual(len(report["rows"]), 32)
        self.assertEqual(report["ddof"], 0)
        self.assertAlmostEqual(report["rows"][0]["python_std"], (0.08 / 3) ** 0.5)
        self.assertTrue(results.compare_matrix(self.entries(1.019))["passed"])
        self.assertFalse(results.compare_matrix(self.entries(1.021))["passed"])

    def test_missing_and_duplicate_cells_fail(self):
        rows = self.entries()
        with self.assertRaisesRegex(ValueError, "95/96"):
            results.compare_matrix(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            results.compare_matrix(rows[:-1] + [rows[0]])

    def test_strict_patience_and_lr(self):
        self.assertEqual(results._selection([1., 1., 1.1, 1.]), (1, 1., 3, [1]))
        self.assertEqual(results._selection([1., 0.9, 0.9, 1.1, 1.]), (2, .9, 3, [1, 2]))
        for vector in ([1., 1., 1.], [1., 1., 1., 1., 0.5]):
            with self.assertRaises(ValueError):
                results._selection(vector)
        self.assertEqual([results._lr(i) for i in range(1, 5)], [.001, .001, .0005, .00025])


class PythonResult(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run_dir = Path(scratch.name)
        self.cell = dict(dataset="ETTh1", horizon=96, seed=2021, device="cuda:0", uuid="GPU-test",
                         data_sha256="a" * 64, counts=[8449, 2785, 2785], channels=7)
        self.config = dict(data=dict(path="data/ETT-small/ETTh1.csv", protocol_id="ett-lsf-v1",
                                    target_columns=results.COLUMNS), window=dict(lookback=96),
                           model=dict(name="waveform", levels=3, node_dim=40, width=32, top_k=6, layers=3, dropout=.3))
        self.source = dict(python={"run_waveform.py": "b" * 64}, environment={"torch": "test"})
        data = dict(name="ETTh1", path="data/ETT-small/ETTh1.csv", sha256="a" * 64, columns=results.COLUMNS,
                    windows=self.cell["counts"], origins_sha256={name: hashlib.sha256(
                       b"".join(struct.pack("<q", i) for i in origins)).hexdigest() for name, origins in
                       zip(("train", "validation", "test"), (range(96, 8545), range(8640, 11425), range(11520, 14305)))})
        model = dict(levels=3, node_dim=40, width=32, top_k=6, layers=3, dropout=.3, lookback=96, horizon=96, channels=7)
        training = dict(epochs=100, max_steps=None, initial_lr=.001, batch_size=32, patience=3,
                        scheduler="type1", beta1=.9, beta2=.999, epsilon=1e-8, weight_decay=0, seed=2021,
                        drop_last=False, checkpoint_history="all", selection="strict_validation_mse_decrease",
                        test_policy="once_after_training_from_best_checkpoint")
        evaluation = dict(windows=2785, samples=2785, elements=2785 * 96 * 7, batches=88, tail_batch_size=1,
                          mse=1., mae=.5)
        test = dict(evaluation, scale="standardized", test_passes=1, best_epoch=1, test_seconds=1., checkpoint="checkpoints/epoch-001")
        epochs = [dict(epoch=i, lr=lr, complete_training_epoch=True, train_windows=8449, train_elements=8449 * 96 * 7,
                       train_batches=265, steps=i * 265, train_tail_batch_size=1, train_mse=1., train_seconds=1.,
                       validation_seconds=1., validation=evaluation) for i, lr in enumerate([.001, .001, .0005, .00025], 1)]
        self.write("epochs.json", epochs)
        self.write("resolved-config.json", dict(model=model, training=training, data=data))
        self.write("metrics.json", test)
        for i in range(1, 5):
            bundle = f"checkpoints/epoch-{i:03}"
            (self.run_dir / bundle).mkdir(parents=True)
            for name in ("model.safetensors", "state.pt"):
                (self.run_dir / bundle / name).write_bytes(b"offline artifact")
            self.write(f"{bundle}/history.json", epochs[:i])
            self.write(f"{bundle}/manifest.json", dict(format_version=1, epoch=i, files={
                name: self.fingerprint(self.run_dir / bundle / name) for name in ("model.safetensors", "state.pt", "history.json")}))
            self.write(f"last-{i:03}.json", dict(epoch=i, path=bundle))
        self.write("best-001.json", dict(epoch=1, path="checkpoints/epoch-001", validation_mse=1.))
        self.receipt = dict(purpose="formal_ett", status="completed", seed=2021, bounded=False,
            source_hashes=self.source["python"], expected_gpu_uuid="GPU-test", expected_data_sha256="a" * 64,
            environment=dict(gpu_uuid="GPU-test", cuda_visible_devices="GPU-test", device="cuda:0", dtype="float32",
                             tf32=False, torch="test"), data=data, model=model, training=training,
            epochs_completed=4, optimizer_steps=1060, best_epoch=1, best_validation_mse=1., stale_epochs=3,
            stop_reason="patience", last_checkpoint="checkpoints/epoch-004", best_checkpoint="checkpoints/epoch-001",
            metrics=test, checkpoint_seconds_by_epoch={str(i): 1. for i in range(1, 5)}, peak_allocated_bytes=100,
            peak_reserved_bytes=200, artifacts={str(path.relative_to(self.run_dir)): self.fingerprint(path)
                                               for path in self.run_dir.rglob("*") if path.is_file()})
        self.write("receipt.json", self.receipt)

    def write(self, name, body):
        (self.run_dir / name).write_text(json.dumps(body))

    @staticmethod
    def fingerprint(path):
        payload = path.read_bytes()
        return dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())

    def verify(self):
        return results.verify_cell("python", self.run_dir, self.cell, self.config, self.source)

    def test_strict_stopping_and_checkpoint_attribution(self):
        row = self.verify()
        self.assertEqual((row["best_epoch"], row["epochs"], row["test_windows"]), (1, 4, 2785))

    def test_reference_hash_mismatch(self):
        self.receipt["source_hashes"] = {"run_waveform.py": "x"}
        self.write("receipt.json", self.receipt)
        with self.assertRaisesRegex(ValueError, "source hashes"):
            self.verify()

    def test_checkpoint_corruption(self):
        (self.run_dir / "checkpoints/epoch-001/model.safetensors").write_bytes(b"torn")
        with self.assertRaisesRegex(ValueError, "checkpoint artifact changed"):
            self.verify()

    def test_short_test_tail(self):
        test = self.receipt["metrics"]
        test["windows"] -= 1
        self.write("metrics.json", test)
        self.write("receipt.json", self.receipt)
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
