"""Offline recovery control tests; no training or CUDA initialization."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p3_rust_resume as recovery
import p3_checkpoint_rebind as rebind


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class RustResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.suite = Path(self.temp.name).resolve()
        self.cell = ("rust", "ETTm2", 192, 2021)
        self.key = recovery.p3.key_for(*self.cell)

    def checkpoint(self, name, steps, parent=None, phase="train"):
        run = self.suite / "rust" / name
        generation = run / "checkpoints" / f"generation-{steps}-42-123"
        state = dict(global_optimizer_step=steps, phase=phase, epochs=[])
        write(generation / "trainer-state.json", state)
        manifest = dict(format_version=2, inference_only=False, device="cuda:1",
                        files=recovery.p3.artifacts([generation / "trainer-state.json"]),
                        training=dict(parent=None))
        manifest["files"] = {Path(k).name: v for k, v in manifest["files"].items()}
        if parent:
            p_run, p_generation = parent
            ref = dict(generation=p_generation.name,
                       manifest_sha256=recovery.p3.sha256(p_generation / "manifest.json"))
            manifest["training"]["parent"] = ref
            write(run / "continuation.json", dict(parent_run=str(p_run),
                  parent_generation=ref["generation"], parent_manifest_sha256=ref["manifest_sha256"]))
        write(generation / "manifest.json", manifest)
        write(run / "last/1.json", dict(version=1, generation=generation.name,
              manifest_sha256=recovery.p3.sha256(generation / "manifest.json")))
        return run, generation

    @patch.object(recovery, "_validate_chain", return_value="cuda:1")
    def test_newer_empty_attempt_does_not_hide_checkpoint(self, _validate):
        original = self.checkpoint(self.key + "-001", 3216)
        (self.suite / "rust" / (self.key + "-999")).mkdir()
        chosen = recovery.candidate(self.suite, {}, self.cell)
        self.assertEqual(chosen["run"], str(original[0]))
        self.assertEqual(chosen["state"]["global_optimizer_step"], 3216)

    @patch.object(recovery, "_validate_chain", return_value="cuda:1")
    def test_recursive_continuation_selects_committed_progress(self, _validate):
        original = self.checkpoint(self.key + "-001", 100)
        first = self.checkpoint("continuation-2021-42-001", 200, original)
        last = self.checkpoint("continuation-2021-42-002", 200, first, phase="complete")
        self.checkpoint("rust-ETTm2-h192-s2023-999", 900)
        chosen = recovery.candidate(self.suite, {}, self.cell)
        self.assertEqual(chosen["generation"], str(last[1]))
        self.assertEqual(len(chosen["chain"]), 3)
        self.assertEqual(chosen["state"]["phase"], "complete")

    @patch.object(recovery, "_validate_chain", return_value="cuda:1")
    def test_payload_corruption_is_not_silently_skipped(self, _validate):
        _, generation = self.checkpoint(self.key + "-001", 100)
        (generation / "trainer-state.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            recovery.candidate(self.suite, {}, self.cell)

    def test_parent_identity_change_is_rejected(self):
        original = self.checkpoint(self.key + "-001", 100)
        child = self.checkpoint("continuation-2021-42-001", 200, original)
        metadata = recovery.p3.read_json(child[0] / "continuation.json")
        metadata["parent_manifest_sha256"] = "forged"
        write(child[0] / "continuation.json", metadata)
        with self.assertRaisesRegex(ValueError, "parent changed"):
            recovery._chain(self.suite, *child)

    def timing(self, run, epoch, *, native=False, torn=False):
        row = dict(epoch=epoch, training_windows=32, train_seconds=2.5,
                   validation_seconds=.5, steady_windows=16, steady_seconds=1.,
                   checkpoint_seconds=.125)
        run.mkdir(parents=True, exist_ok=True)
        path = run / ("performance-native.jsonl" if native else "performance.jsonl")
        path.write_text(json.dumps(row) + "\n" + ('{"epoch":' if torn else ""))
        return row

    def test_performance_uses_measured_ancestor_and_native_suffix(self):
        root, child = self.suite / "a", self.suite / "b"
        first, second = self.timing(root, 1), self.timing(child, 2, native=True)
        # A previously assembled full log must not become a second independent measurement.
        (child / "performance.jsonl").write_text("not used")
        chain = [dict(run=str(root), state=dict(epochs=[first])),
                 dict(run=str(child), state=dict(epochs=[first, second]))]
        rows, missing, sources = recovery._performance(chain, [first, second])
        self.assertEqual(rows, [first, second])
        self.assertEqual(missing, [])
        self.assertEqual(sources[-1].name, "performance-native.jsonl")

    def test_torn_final_line_preserves_explicit_missing_epoch(self):
        run = self.suite / "a"
        first = self.timing(run, 1, torn=True)
        second = dict(first, epoch=2)
        chain = [dict(run=str(run), state=dict(epochs=[first, second]))]
        rows, missing, _ = recovery._performance(chain, [first, second])
        self.assertEqual(rows, [first])
        self.assertEqual(missing, [2])
        path = run / "performance.jsonl"
        path.write_text(path.read_text() + "\n")
        with self.assertRaises(json.JSONDecodeError):
            recovery._performance(chain, [first, second])

    def test_epoch_after_selected_checkpoint_cannot_supply_timing(self):
        run = self.suite / "a"
        row = self.timing(run, 2)
        rows, missing, _ = recovery._performance([dict(run=str(run), state=dict(epochs=[]))], [row])
        self.assertEqual(rows, [])
        self.assertEqual(missing, [2])

    def test_resume_cannot_move_to_another_physical_gpu(self):
        with self.assertRaisesRegex(ValueError, "original physical GPU"):
            recovery.run_cell(self.suite, {}, self.cell, "cuda:0", None,
                              candidate=dict(device="cuda:1"))

    def portability_source(self):
        run, generation = self.checkpoint(self.key + "-001", 100)
        best = run / "checkpoints" / "generation-50-42-123"
        import shutil
        shutil.copytree(generation, best)
        for path in (generation, best):
            state = recovery.p3.read_json(path / "trainer-state.json")
            state["best_generation"] = best.name
            write(path / "trainer-state.json", state)
            environment = dict(gpu_memory_bytes="25243287552", gpu_uuid_and_driver="GPU-example, 595",
                               cuda_driver_api="13020", other="must stay exact")
            write(path / "environment.json", environment)
            manifest = recovery.p3.read_json(path / "manifest.json")
            manifest["provenance"] = dict(environment=environment, source_sha256="original-source")
            manifest["files"] = {Path(k).name: v for k, v in recovery.p3.artifacts(
                [path / "environment.json", path / "trainer-state.json"]).items()}
            write(path / "manifest.json", manifest)
        write(run / "last/1.json", dict(version=1, generation=generation.name,
              manifest_sha256=recovery.p3.sha256(generation / "manifest.json")))
        measurement = dict(method="CUDA Driver cuInit/cuDeviceGet/cuDeviceGetUuid/cuDeviceTotalMem_v2",
                           tensors_allocated=False, cuda_driver_api="13020",
                           devices=[{}, dict(logical_index=1, uuid="GPU-example", gpu_memory_bytes="25252724736")])
        return run, generation, best, measurement

    def test_portability_copies_last_and_best_without_mutating_originals(self):
        run, source, best, measurement = self.portability_source()
        original = recovery.p3.artifacts([p for p in run.rglob("*") if p.is_file()])
        with patch.object(rebind, "probe", return_value=measurement):
            target = rebind.prepare(self.suite, {}, source)
        self.assertNotEqual(target, source)
        self.assertEqual(rebind.verify(target.parent.parent, self.suite), source)
        self.assertTrue((target.parent / best.name / "manifest.json").exists())
        recovery.p3.verify_artifacts(original)
        self.assertEqual((target / "trainer-state.json").read_bytes(), (source / "trainer-state.json").read_bytes())
        child = self.checkpoint("continuation-2021-42-001", 200, (target.parent.parent, target))
        chain = recovery._chain(self.suite, *child)
        self.assertEqual([n["generation"] for n in chain], [str(source), str(child[1])])
        self.assertEqual(chain[-1]["native_checkpoint"], str(target))
        with patch.object(recovery, "_validate_chain", return_value="cuda:1"):
            chosen = recovery.candidate(self.suite, {}, self.cell)
        self.assertEqual(chosen["run"], str(child[0]))

    def test_portability_rejects_changed_other_metadata_even_with_updated_inventory(self):
        _, source, _, measurement = self.portability_source()
        with patch.object(rebind, "probe", return_value=measurement):
            target = rebind.prepare(self.suite, {}, source)
        run = target.parent.parent
        manifest = recovery.p3.read_json(target / "manifest.json")
        manifest["provenance"]["source_sha256"] = "different-source"
        write(target / "manifest.json", manifest)
        proof = recovery.p3.read_json(run / "checkpoint-rebind.json")
        proof["adapted_artifacts"].update(recovery.p3.artifacts([target / "manifest.json"]))
        write(run / "checkpoint-rebind.json", proof)
        with self.assertRaisesRegex(ValueError, "beyond total memory"):
            rebind.verify(run, self.suite)

    def test_portability_no_drift_does_not_copy(self):
        _, source, _, measurement = self.portability_source()
        measurement["devices"][1]["gpu_memory_bytes"] = "25243287552"
        with patch.object(rebind, "probe", return_value=measurement):
            self.assertEqual(rebind.prepare(self.suite, {}, source), source)
        self.assertEqual(list((self.suite / "rust").glob("rebind-*")), [])


if __name__ == "__main__":
    unittest.main()
