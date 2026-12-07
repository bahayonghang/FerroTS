"""Protocol boundary regressions for independent WaveForM data preparation."""
import sys
import tomllib
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/reference"))
sys.path.insert(0, str(ROOT / "tools/validation"))
from waveform_data import ProtocolData
from waveform_preflight import model_config


class WaveformProtocolTests(unittest.TestCase):
    def example(self):
        return ProtocolData("Weather", "data/weather/weather.csv", "sample", ["x", "y"],
                            np.arange(800, dtype=np.float32).reshape(400, 2), np.zeros(2), np.ones(2), 200,
                            [(0, 200, 0), (0, 300, 1), (0, 400, 2)], [(0, 200), (200, 300), (300, 400)],
                            {"row_boundaries": [0, 200, 300, 400]})

    def test_validation_history_precedes_split_but_targets_do_not(self):
        data = self.example()
        origins = data.origins(15)
        self.assertEqual([len(part) for part in origins], [90, 86, 86])
        x, y = data.batch(origins[1][-1:], 15)
        self.assertEqual(x.shape, (1, 96, 2))
        self.assertEqual(y.shape, (1, 15, 2))
        np.testing.assert_array_equal(x[0], data.values[189:285])
        np.testing.assert_array_equal(y[0], data.values[285:300])

    def test_segment_gap_never_enters_a_window(self):
        data = self.example()
        data.spans = [(0, 150, 0), (160, 200, 0), (200, 300, 1), (300, 400, 2)]
        origins = data.origins(15)
        self.assertEqual([len(part) for part in origins], [40, 0, 0])
        self.assertEqual(origins[0][-1], 135)

    def test_training_schedule_and_full_tail_are_encoded(self):
        config = tomllib.loads(model_config(self.example(), 720, 2023, "cuda:1"))
        self.assertEqual(config["train"]["max_epochs"], 100)
        self.assertEqual(config["train"]["seed"], 2023)
        self.assertEqual(config["train"]["learning_rate"], 0.001)
        self.assertFalse(config["train"]["drop_last"])
        self.assertEqual(config["model"]["name"], "waveform")
        self.assertEqual(config["data"]["input_columns"], ["x", "y"])


if __name__ == "__main__":
    unittest.main()
