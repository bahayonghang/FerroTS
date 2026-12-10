"""Paired ETT evidence regressions with synthetic payloads."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p1_acceptance import read_json, sha256
import test_waveform_ett_results as formal
import waveform_ett_paired_results as paired


class PairedResult(unittest.TestCase):
    def setUp(self):
        fixture = self.fixture = formal.PythonResult()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        output = self.output = fixture.run_dir
        rng = output / "rng"
        rng.mkdir()
        windows = self.windows = fixture.cell["counts"][0]
        self.cell = dict(fixture.cell, source_sha256="b" * 64, config_sha256="c" * 64, exporter_sha256="d" * 64)
        self.source = dict(fixture.source, rust=self.cell["source_sha256"])
        words = self.post_init = dict(format_version=1, algorithm="mt19937-pytorch-cpu-v1", index=10, words=list(range(624)))
        (rng / "initial.safetensors").write_bytes(b"synthetic initial weights")
        fixture.write("rng/post-init.json", words)
        initial = dict(path=str(rng / "initial.safetensors"), sha256=sha256(rng / "initial.safetensors"))
        state = dict(path=str(rng / "post-init.json"), sha256=sha256(rng / "post-init.json"))
        order = b"".join(struct.pack("<Q", row) for row in range(windows))
        masks = bytes((windows - 1) * 84 + 11 + 42 + 21 + 11)
        order_sha, masks_sha = [hashlib.sha256(payload).hexdigest() for payload in (order, masks)]
        identity = {name: self.cell[name] for name in ("data_sha256", "source_sha256", "config_sha256", "exporter_sha256")}
        identity["protocol"] = paired.PROTOCOL
        self.plan = dict(format_version=1, dataset="ETTh1", horizon=96, seed=2021, train_windows=windows,
                         identity=identity, initial=initial, post_init=state,
                         first_epoch=dict(order_sha256=order_sha, masks_sha256=masks_sha),
                         epoch_orders={str(epoch): order_sha for epoch in range(1, 101)})
        self.plan_path = output / "frozen.json"
        fixture.write("frozen.json", self.plan)
        self.cell["rng_plan_sha256"] = sha256(self.plan_path)
        (output / "rng-plan.json").write_bytes(self.plan_path.read_bytes())
        fixture.receipt.update(paired_rng_plan_sha256=self.cell["rng_plan_sha256"], paired_rng_plan_path=str(self.plan_path),
                               paired_rng=dict(identity=identity, initial_sha256=initial["sha256"], post_init_sha256=state["sha256"],
                                               exporter_path=str(output / "synthetic-exporter"), exporter_sha256=identity["exporter_sha256"],
                                               resume_supported=False, checkpoint_shuffle_rng="placeholder_not_used"))
        epochs = read_json(output / "epochs.json")
        for epoch, row in enumerate(epochs, 1):
            row.update(order_sha256=order_sha, masks_sha256=masks_sha, masks_bytes=len(masks), next_forward_id=epoch * 265)
            (rng / f"order-{epoch}.bin").write_bytes(order)
            (rng / f"masks-{epoch}.bin").write_bytes(masks)
            fixture.write(f"rng/export-{epoch}.json", dict(epoch=epoch, horizon=96, seed=2021, train_windows=windows,
                next_forward_id=epoch * 265, order_sha256=order_sha, masks_sha256=masks_sha, masks_bytes=len(masks)))
            checkpoint = f"checkpoints/epoch-{epoch:03}"
            fixture.write(f"{checkpoint}/history.json", epochs[:epoch])
            manifest = read_json(output / checkpoint / "manifest.json")
            record = fixture.fingerprint(output / checkpoint / "history.json")
            manifest["files"]["history.json"] = record
            fixture.write(f"{checkpoint}/manifest.json", manifest)
            fixture.receipt["artifacts"][f"{checkpoint}/history.json"] = record
        fixture.write("epochs.json", epochs)
        fixture.write("receipt.json", fixture.receipt)

    def verify(self):
        return paired.verify_paired_cell("python", self.output, self.cell, self.fixture.config, self.source, self.plan_path)

    def test_full_formal_contract_with_paired_inputs(self):
        self.assertEqual(self.verify()["best_epoch"], 1)

    def test_rejects_unfrozen_epoch_input(self):
        location = self.output / "rng/masks-2.bin"
        payload = bytearray(location.read_bytes())
        payload[0] = 1
        location.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "mask payload differs at epoch 2"):
            self.verify()

    def test_rejects_plan_rewrite(self):
        self.plan["epoch_orders"]["3"] = "e" * 64
        self.fixture.write("frozen.json", self.plan)
        with self.assertRaisesRegex(ValueError, "plan identity"):
            self.verify()

    def test_rejects_out_of_bounds_order_and_nonzero_tail_padding(self):
        path = self.output / "payload"
        path.write_bytes(struct.pack("<2Q", 0, 2))
        with self.assertRaisesRegex(ValueError, "does not permute"):
            paired._verify_order(path, sha256(path), 2, 1)
        path.write_bytes(bytes([0b0000_1000]))
        with self.assertRaisesRegex(ValueError, "invalid tail padding"):
            paired._verify_masks(path, sha256(path), 0, [3], 1)

    def test_rust_best_anchors_next_epoch_and_last_anchors_final_epoch(self):
        epochs = [{"epoch": i} for i in range(1, 5)]
        plan = dict(self.plan, epoch_orders={str(i): f"{i:064x}" for i in range(1, 101)})
        self.fixture.write("train-summary.json", {"epochs": epochs})
        for epoch, phase, state_epoch, offset in ((1, "train", 2, 0), (4, "complete", 4, self.windows)):
            generation = f"checkpoints/rust-generation-{epoch}"
            (self.output / generation).mkdir()
            self.fixture.write(f"{generation}/manifest.json", dict(epoch=epoch, training=dict(rng_version=1, dropout_site_version=1)))
            self.fixture.write(f"{generation}/trainer-state.json", dict(phase=phase, epoch=state_epoch, next_batch_offset=offset,
                order_sha256=plan["epoch_orders"][str(state_epoch)], epochs=epochs[:epoch],
                next_forward_id=epoch * 265, global_optimizer_step=epoch * 265))
            self.fixture.write(f"{generation}/rng-state.json", dict(format_version=1, sampling_policy=paired.SAMPLING_POLICY,
                seed=2021, post_init=self.post_init, next_forward_id=epoch * 265, dropout_site_version=1))
        for path in (self.output / "checkpoints").glob("epoch-*"):
            for artifact in path.iterdir():
                artifact.unlink()
            path.rmdir()
        result = dict(best_epoch=1, epochs=4)
        paired._verify_rust_rng(self.output, self.cell, result, plan, self.post_init)
        best = "checkpoints/rust-generation-1/trainer-state.json"
        state = json.loads((self.output / best).read_text())
        state["order_sha256"] = plan["epoch_orders"]["1"]
        self.fixture.write(best, state)
        with self.assertRaisesRegex(ValueError, "order or boundary differs at checkpoint epoch 1"):
            paired._verify_rust_rng(self.output, self.cell, result, plan, self.post_init)


if __name__ == "__main__":
    unittest.main()
