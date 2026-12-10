import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p1_acceptance import artifacts, sha256
import waveform_ett as ett


class WaveformEttControllerTest(unittest.TestCase):
    def test_approved_matrix_and_isolated_gpu_command(self):
        self.assertEqual(len({ett.key(cell) for cell in ett.matrix()}), 96)
        self.assertEqual({cell["dataset"] for cell in ett.matrix()}, set(ett.DATASETS))
        self.assertEqual(ett.APPROVAL["gpu_seconds"], 190 * 3600)
        self.assertEqual(ett.APPROVAL["disk_bytes"], 30 * (1 << 30))
        self.assertEqual(ett.APPROVAL["disk_stop_bytes"], 30 * (1 << 30) * 85 // 100)
        suite = Path("/formal")
        info = {"binary": "/formal/bin/ferrots", "profiles": {"ETTm2-720": {"config": "/formal/case.toml"}}}
        cell = dict(dataset="ETTm2", horizon=720, seed=2023, engine="python", uuid=ett.DEVICES[1],
                    device="cuda:0", data_sha256="a" * 64)
        command, = ett.cell_commands(suite, info, cell, suite / "attempt")
        self.assertEqual(command[command.index("--expected-gpu-uuid") + 1], ett.DEVICES[1])
        self.assertEqual(command[command.index("--device") + 1], "cuda:0")
        self.assertNotIn("--max-steps", command)
        train, evaluate = ett.cell_commands(suite, info, dict(cell, engine="rust", device="cuda:1"), suite / "attempt")
        self.assertEqual(train[train.index("--device") + 1], "cuda:1")
        self.assertEqual(evaluate[evaluate.index("--checkpoint") + 1], "/formal/attempt/output/best")

    def test_receipt_requires_assigned_pid_and_persisted_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp)
            (suite / "suite.json").write_text("{}")
            log = suite / "stdout.log"
            log.write_text("training succeeded")
            gpu = ett.DEVICES[1]
            receipt = dict(directory=tmp, suite_sha256=sha256(suite / "suite.json"), command=["training"],
                exit_code=0, files=artifacts([log]), budget=dict(returncode=0, status="finished", command=["training"],
                gpus=[1], gpu_uuids=[gpu], pgid=123, observed_compute_by_gpu={gpu: {"pgid": 123}}))
            (suite / "receipt.json").write_text(json.dumps(receipt))
            ett.verify_receipt(receipt, suite, dict(gpu=1, uuid=gpu), require_gpu_observed=True)
            with self.assertRaisesRegex(ValueError, "successful GPU reservation"):
                ett.verify_receipt(receipt, suite, dict(gpu=0, uuid=ett.DEVICES[0]), require_gpu_observed=True)
            log.write_text("altered training")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                ett.verify_receipt(receipt, suite, dict(gpu=1, uuid=gpu))


if __name__ == "__main__":
    unittest.main()
