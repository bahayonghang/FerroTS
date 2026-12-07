"""Compare independent Python protocol preparation with the production Rust CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/reference"))
from waveform_data import PUBLIC, digest, load_dataset

TRAINING = {
    "dtype": "f32", "batch_size": 32, "drop_last": False, "accumulation_steps": 1,
    "seeds": [2021, 2022, 2023], "optimizer": "adam", "beta1": 0.9, "beta2": 0.999,
    "eps": 1e-8, "weight_decay": 0.0, "lr_schedule": "type1", "patience": 3,
    "shuffle": [True, False, False], "early_stop": "strict_decrease", "validation_loss": "element_weighted",
    "training_test_access": False, "max_epochs_public": 100, "learning_rate_public": 0.001,
    "max_epochs_cement": 10, "learning_rate_cement": 0.0001,
}


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def probe_config(data, horizon):
    if data.name == "cement":
        content = (ROOT / "configs/engineering/informer-cement-h15.toml").read_text()
        return content.split("[model]")[0].replace("horizon = 15", f"horizon = {horizon}") + '\n[model]\nname = "last_value"\n'
    _, train, validation, end = data.metadata["row_boundaries"]
    interval = 600 if data.name == "Weather" else 900 if data.name.startswith("ETTm") else 3600
    return f'''schema_version = 1
[data]
protocol_id = "{'custom-lsf-v1' if data.name == 'Weather' else 'ett-lsf-v1'}"
path = {json.dumps(data.path)}
timestamp_column = "date"
timestamp_format = "%Y-%m-%d %H:%M:%S"
interval_seconds = {interval}
input_columns = {json.dumps(data.columns, ensure_ascii=False)}
target_columns = {json.dumps(data.columns, ensure_ascii=False)}
time_features = "h"
sort = "preserve"
duplicates = "preserve"
[data.split]
kind = "rows"
train_end = {train}
validation_end = {validation}
test_end = {end}
[window]
lookback = 96
horizon = {horizon}
gap = 0
stride = 1
[model]
name = "last_value"
'''


def model_config(data, horizon, seed=2021, device="cuda:0", model=None):
    """Generate the training config with the same data contract as preflight."""
    model = model or {"name": "waveform", "levels": 3, "node_dim": 40, "width": 32,
                      "top_k": 6, "layers": 3, "dropout": 0.30}
    model_lines = [f"{key} = {json.dumps(value)}" for key, value in model.items()]
    epochs, learning_rate = (10, 0.0001) if data.name == "cement" else (100, 0.001)
    return probe_config(data, horizon).split("[model]")[0] + "[model]\n" + "\n".join(model_lines) + f"""
[train]
seed = {seed}
device = {json.dumps(device)}
dtype = "f32"
batch_size = 32
drop_last = false
accumulation_steps = 1
beta1 = 0.9
beta2 = 0.999
eps = 1e-8
weight_decay = 0.0
max_epochs = {epochs}
patience = 3
learning_rate = {learning_rate}
lr_schedule = "type1"
[output]
root = "runs"
checkpoint_history = "final"
"""


def run(binary, destination, names):
    destination = destination.resolve()
    if not destination.is_relative_to(ROOT / "runs"):
        raise ValueError("preflight evidence must be stored under runs/")
    destination.mkdir(parents=True, exist_ok=False)
    manifest = tomllib.loads((ROOT / "docs/datasets/manifest.toml").read_text())
    known_hashes = {entry["path"]: entry["sha256"] for entry in manifest["file"]}
    known_hashes["data/阳泉回转窑联合训练孪生样本/data_in.csv"] = "52145f5a4ef4a5d69f10ab851274efe0f324ca8dc1e8a577746d1e1a2eac2b80"
    result = {"passed": False, "binary": str(binary), "binary_sha256": digest(binary),
              "tools": {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__), ROOT / "tools/reference/waveform_data.py")},
              "training": TRAINING, "datasets": {}}
    for name in names:
        started = time.monotonic()
        data = load_dataset(name)
        if data.sha256 != known_hashes[data.path]:
            raise ValueError(f"{name}: input hash changed")
        record = {"path": data.path, "sha256": data.sha256, "columns": data.columns,
                  "metadata": data.metadata, "spans": data.spans, "target_bounds": data.target_bounds,
                  "mean": data.mean.tolist(), "scale": data.scale.tolist(), "train_rows": data.train_rows,
                  "python_prepare_seconds": time.monotonic() - started, "horizons": {}}
        for horizon in ((15, 30, 60) if name == "cement" else (96, 192, 336, 720)):
            key = f"{name}-{horizon}"
            config = destination / (key + ".toml")
            config.write_text(probe_config(data, horizon), encoding="utf-8")
            command = [str(binary), "data", "inspect", "--config", str(config), "--cache-dir", str(destination / "cache")]
            started = time.monotonic()
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            (destination / (key + ".stdout")).write_text(completed.stdout)
            (destination / (key + ".stderr")).write_text(completed.stderr)
            write_json(destination / (key + "-receipt.json"), {"command": command, "exit_code": completed.returncode,
                        "seconds": time.monotonic() - started, "config_sha256": digest(config)})
            completed.check_returncode()
            report = json.loads(completed.stdout)
            origins = data.origins(horizon)
            counts = [len(part) for part in origins]
            if counts != report["window_counts"]:
                raise ValueError(f"{key}: Python {counts} vs Rust {report['window_counts']}")
            scaler = report["scaler"]["columns"]
            assert [row["name"] for row in scaler] == data.columns, key
            assert all(row["count"] == data.train_rows for row in scaler), key
            np.testing.assert_allclose(data.mean, [row["mean"] for row in scaler], atol=1e-9, rtol=1e-10)
            np.testing.assert_allclose(data.scale, [row["scale"] for row in scaler], atol=1e-9, rtol=1e-10)
            audit = report["window_audit"]
            assert audit["checked"] == sum(counts) and audit["all_same_segment"] and audit["all_target_split"], key
            assert report["cache"]["source_sha256"] == data.sha256, key
            if name == "cement":
                for field in ("rows", "running_segments", "segment_rows", "usable_rows", "split_segments"):
                    expected = data.metadata["grid_rows" if field == "rows" else field]
                    assert report["prepared"][field] == expected, (key, field)
            tails = []
            for part in origins:
                tail_count = (len(part) - 1) % 32 + 1
                x, y = data.batch(part[-tail_count:], horizon)
                assert x.shape == (tail_count, 96, len(data.columns)) and y.shape == (tail_count, horizon, len(data.columns))
                assert x.dtype == y.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
                tails.append(tail_count)
            record["horizons"][horizon] = {"python_counts": counts, "rust_counts": report["window_counts"],
                                          "tail_batches": tails, "first_origin": [int(p[0]) for p in origins],
                                          "last_origin": [int(p[-1]) for p in origins], "window_audit": audit}
            print(key, counts, "tail", tails, flush=True)
        result["datasets"][name] = record
        write_json(destination / (name + "-python.json"), record)
    result["passed"] = True
    write_json(destination / "preflight.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "target/linux-cuda/debug/ferrots")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=[*PUBLIC, "cement"], default=[*PUBLIC, "cement"])
    args = parser.parse_args()
    run(args.binary.resolve(), args.output, args.datasets)
