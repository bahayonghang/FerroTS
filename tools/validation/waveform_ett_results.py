"""Verify formal WaveForM ETT outputs and compute the 32 alignment rows."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import tomllib

from p1_acceptance import bundle_at, read_json, require, sha256

DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
HORIZONS = (96, 192, 336, 720)
SEEDS = (2021, 2022, 2023)
ENGINES = ("rust", "python")
COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
BATCH, MAX_EPOCHS, PATIENCE = 32, 100, 3
LR = 0.001


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _batches(windows):
    return (windows + BATCH - 1) // BATCH


def _lr(epoch):
    return LR * 0.5 ** max(epoch - 2, 0)


def _selection(losses):
    require(1 <= len(losses) <= MAX_EPOCHS and all(map(_number, losses)), "invalid epoch losses or count")
    best_epoch, best_loss, stale = 0, math.inf, 0
    improvements = []
    for epoch, loss in enumerate(losses, 1):
        require(stale < PATIENCE, "training continued beyond the patience boundary")
        if loss < best_loss:
            best_epoch, best_loss, stale = epoch, loss, 0
            improvements.append(epoch)
        else:
            stale += 1
    require(len(losses) == MAX_EPOCHS or stale == PATIENCE, "training ended before patience or max epochs")
    return best_epoch, best_loss, stale, improvements


def _metrics(mse, mae):
    require(_number(mse) and _number(mae), "invalid standardized test metrics")
    require(mae * mae <= mse + 1e-8 * max(mse, 1), "standardized MAE and MSE disagree")
    return {"mse": mse, "mae": mae}


def _ett_origins(name, horizon):
    factor = 4 if name.startswith("ETTm") else 1
    train, validation, end = (n * factor for n in (8640, 11520, 14400))
    return [range(start, stop - horizon + 1) for start, stop in
            ((96, train), (train, validation), (validation, end))]


def _count(record, windows, elements):
    require(record["windows"] == record["samples"] == windows and record["elements"] == elements
            and record["batches"] == _batches(windows)
            and record["tail_batch_size"] == (windows - 1) % BATCH + 1, "Python evaluation coverage differs")
    _metrics(record["mse"], record["mae"])


def _verify_python(directory, cell, config, origins, expected_source):
    receipt = read_json(directory / "receipt.json")
    epochs = read_json(directory / "epochs.json")
    test = read_json(directory / "metrics.json")
    expected_hash = cell["data_sha256"]
    environment = receipt["environment"]
    data = receipt["data"]
    train, validation, testing = cell["counts"]
    channels, horizon = cell["channels"], cell["horizon"]
    shape = horizon * channels
    require(receipt["purpose"] == "formal_ett" and receipt["status"] == "completed"
            and receipt["seed"] == cell["seed"] and receipt["bounded"] is False, "Python run identity differs")
    require(receipt["source_hashes"] == expected_source["python"] and all(
            environment.get(name) == value for name, value in expected_source["environment"].items()),
            "Python runtime source hashes or locked environment differ")
    require(receipt["expected_gpu_uuid"] == environment["gpu_uuid"] == cell["uuid"]
            and environment["cuda_visible_devices"] == cell["uuid"] and environment["device"] == cell["device"] == "cuda:0"
            and environment["dtype"] == "float32" and environment["tf32"] is False, "Python device or precision differs")
    require(receipt["expected_data_sha256"] == data["sha256"] == expected_hash and data["name"] == cell["dataset"]
            and data["path"] == config["data"]["path"] and data["columns"] == COLUMNS
            and data["windows"] == cell["counts"], "Python dataset or column order differs")
    expected_origins = {name: hashlib.sha256(b"".join(struct.pack("<q", origin) for origin in rows)).hexdigest()
                        for name, rows in zip(("train", "validation", "test"), origins)}
    require(data["origins_sha256"] == expected_origins, "Python forecast origins differ")
    expected_model = {name: value for name, value in config["model"].items() if name != "name"}
    expected_model.update(lookback=config["window"]["lookback"], horizon=horizon, channels=channels)
    training = dict(epochs=MAX_EPOCHS, max_steps=None, initial_lr=LR, batch_size=BATCH, patience=PATIENCE,
                    scheduler="type1", beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0,
                    seed=cell["seed"], drop_last=False, checkpoint_history="all",
                    selection="strict_validation_mse_decrease", test_policy="once_after_training_from_best_checkpoint")
    require(read_json(directory / "resolved-config.json") == dict(model=expected_model, training=training, data=data)
            and receipt["training"] == training and receipt["model"] == expected_model,
            "Python model or training profile differs")
    checkpoint_times = receipt["checkpoint_seconds_by_epoch"]
    require(set(checkpoint_times) == {str(i) for i in range(1, len(epochs) + 1)}
            and all(map(_number, checkpoint_times.values())), "Python checkpoint timings differ")
    for i, row in enumerate(epochs, 1):
        require(row["epoch"] == i and row["lr"] == _lr(i) and row["complete_training_epoch"] is True
                and row["train_windows"] == train and row["train_elements"] == train * shape
                and row["train_batches"] == _batches(train) and row["steps"] == i * _batches(train)
                and row["train_tail_batch_size"] == (train - 1) % BATCH + 1
                and all(_number(row[name]) for name in ("train_mse", "train_seconds", "validation_seconds")),
                f"Python training epoch {i} differs")
        require("test" not in row, "Python accessed test during training")
        _count(row["validation"], validation, validation * shape)
    best_epoch, best_loss, stale, improvements = _selection([row["validation"]["mse"] for row in epochs])
    require(receipt["epochs_completed"] == len(epochs) and receipt["optimizer_steps"] == len(epochs) * _batches(train)
            and receipt["best_epoch"] == best_epoch and receipt["best_validation_mse"] == best_loss
            and receipt["stale_epochs"] == stale and receipt["stop_reason"] == ("patience" if stale == PATIENCE else "max_epochs"),
            "Python stopping or best selection differs")
    for label, expected in (("last", list(range(1, len(epochs) + 1))), ("best", improvements)):
        require({path.name for path in directory.glob(f"{label}-*.json")} == {f"{label}-{i:03}.json" for i in expected},
                f"Python {label} references differ")
        for i in expected:
            path = f"checkpoints/epoch-{i:03}"
            ref = dict(epoch=i, path=path)
            if label == "best":
                ref["validation_mse"] = epochs[i - 1]["validation"]["mse"]
            require(read_json(directory / f"{label}-{i:03}.json") == ref, f"Python {label} reference failed at epoch {i}")
    for i in range(1, len(epochs) + 1):
        path = f"checkpoints/epoch-{i:03}"
        bundle = directory / path
        manifest = read_json(bundle / "manifest.json")
        require(manifest["format_version"] == 1 and manifest["epoch"] == i
                and set(manifest["files"]) == {"model.safetensors", "state.pt", "history.json"},
                f"Python checkpoint manifest differs at epoch {i}")
        require(all(receipt["artifacts"].get(f"{path}/{name}") == record for name, record in manifest["files"].items()),
                f"Python checkpoint differs from its receipt at epoch {i}")
        if i in {best_epoch, len(epochs)}:
            for name, record in manifest["files"].items():
                require((bundle / name).stat().st_size == record["bytes"] and sha256(bundle / name) == record["sha256"],
                        f"Python checkpoint artifact changed: {bundle / name}")
            require(read_json(bundle / "history.json") == epochs[:i], "Python checkpoint history differs from settled epochs")
    require(receipt["metrics"] == test and test["scale"] == "standardized" and test["test_passes"] == 1
            and test["best_epoch"] == best_epoch and test["checkpoint"] == receipt["best_checkpoint"] == f"checkpoints/epoch-{best_epoch:03}"
            and receipt["last_checkpoint"] == f"checkpoints/epoch-{len(epochs):03}" and _number(test["test_seconds"]),
            "Python test is not the single final pass from the strict best checkpoint")
    _count(test, testing, testing * shape)
    return dict(_metrics(test["mse"], test["mae"]), best_epoch=best_epoch, epochs=len(epochs),
                test_windows=testing, test_elements=test["elements"],
                train_seconds=sum(row["train_seconds"] for row in epochs),
                validation_seconds=sum(row["validation_seconds"] for row in epochs),
                checkpoint_seconds=sum(checkpoint_times.values()), test_seconds=test["test_seconds"],
                peak_allocated_bytes=receipt["peak_allocated_bytes"], peak_reserved_bytes=receipt["peak_reserved_bytes"])


def _verify_rust(directory, cell, config, expected_source):
    actual = tomllib.loads((directory / "resolved-config.toml").read_text())
    expected_training = dict(config["train"], seed=cell["seed"], device=cell["device"])
    actual_training = {"drop_last": False, **actual["train"]}
    require(actual["model"] == config["model"] and actual["window"] == config["window"]
            and actual_training == expected_training
            and all(actual["data"].get(k) == v for k, v in config["data"].items())
            and not actual["data"].get("future_known_columns")
            and actual["output"].get("checkpoint_history", "final") == "final", "Rust execution profile differs")
    summary = read_json(directory / "train-summary.json")
    test = read_json(directory / "evaluation.json")
    epochs = summary["epochs"]
    train, validation, testing = cell["counts"]
    horizon, channels = cell["horizon"], cell["channels"]
    shape = horizon * channels
    require(summary["format_version"] == 2 and summary["model"] == "waveform"
            and summary.get("status") != "paused" and summary["source_sha256"] == expected_source
            and summary["data_sha256"] == test["data_sha256"] == cell["data_sha256"], "Rust run or dataset identity differs")
    performance = [json.loads(line) for line in (directory / "performance.jsonl").read_text().splitlines()]
    require(len(performance) == len(epochs), "Rust performance row coverage differs")
    for i, (row, measured) in enumerate(zip(epochs, performance), 1):
        require(row["epoch"] == i and row["learning_rate"] == _lr(i)
                and row["training_windows"] == train and row["valid_labels"] == train * shape
                and row["skipped_empty_batches"] == 0 and row["optimizer_steps"] == row["next_forward_id"] == i * _batches(train)
                and all(_number(row[name]) for name in ("train_loss", "train_seconds", "validation_seconds")),
                f"Rust training epoch {i} differs")
        require(all(measured[name] == row[name] for name in ("epoch", "training_windows", "train_seconds", "validation_seconds"))
                and _number(measured["checkpoint_seconds"]), f"Rust performance epoch {i} differs")
    n = len(epochs)
    require(summary["access"] == {"windows": [n * train, n * validation, 0], "batches": [n * _batches(train), n * _batches(validation), 0]}
            and summary["optimizer_steps"] == summary["next_forward_id"] == n * _batches(train),
            "Rust split access, tail coverage, or optimizer steps differ")
    best_epoch, best_loss, stale, _ = _selection([row["validation_loss"] for row in epochs])
    require(summary["best_epoch"] == best_epoch and summary["best_validation_loss"] == best_loss,
            "Rust strict best selection differs")
    best, last = (bundle_at(directory, label) for label in ("best", "last"))
    expected_model = dict(model="waveform", dtype="f32", model_version=1, format_version=2, inference_only=False,
                          seed=cell["seed"], device=cell["device"], data_sha256=cell["data_sha256"])
    for bundle, epoch in ((best, best_epoch), (last, n)):
        checkpoint = read_json(bundle / "manifest.json")
        provenance = checkpoint["provenance"]
        require(set(checkpoint["files"]) == {"model.safetensors", "optimizer.safetensors", "optimizer-state.json",
                "buffers.safetensors", "rng-state.json", "scheduler-state.json", "trainer-state.json", "scaler.json",
                "data-schema.json", "resolved-config.toml", "environment.json"}, "Rust full-state checkpoint files differ")
        require(checkpoint["epoch"] == epoch and all(checkpoint.get(k) == v for k, v in expected_model.items())
                and checkpoint["validation_loss"] == epochs[epoch - 1]["validation_loss"]
                and checkpoint["config_sha256"] == sha256(bundle / "resolved-config.toml")
                and provenance["source_sha256"] == expected_source
                and provenance["environment"]["features"] == "cuda"
                and provenance["environment"]["gpu_uuid_and_driver"].split(",")[0] == cell["uuid"], "Rust checkpoint provenance differs")
        require(all(checkpoint["training"][k] == v for k, v in
                    dict(lookback=96, horizon=horizon, channels=channels, parent=None).items()), "Rust checkpoint window identity differs")
        require(tomllib.loads((bundle / "resolved-config.toml").read_text()) == actual, "Rust checkpoint execution config differs")
    state = read_json(last / "trainer-state.json")
    require(state["phase"] == "complete" and state["epoch"] == n and state["early"]["stale"] == stale
            and state["end_reason"] == ("early_stopping" if stale == PATIENCE else "max_epochs")
            and state["early"]["best_epoch"] == best_epoch and state["early"]["best"] == best_loss
            and state["epochs"] == epochs and state["access"] == summary["access"],
            "Rust last checkpoint is not the complete training state")
    require(test["checkpoint_sha256"] == sha256(best / "manifest.json") and test["run_id"] == summary["run_id"]
            and test["protocol_id"] == "ett-lsf-v1" and test["model"] == "waveform" and test["seed"] == cell["seed"]
            and test["split"] == 2 and test["sampling_policy"] == "evaluation-split-batch-v1"
            and test["batch_size"] == BATCH and test["windows"] == testing and _number(test["seconds"]),
            "Rust evaluation checkpoint or test coverage differs")
    standardized = test["metrics"]["standardized"]
    overall = standardized["overall"]
    require(overall["count"] == testing * shape and set(standardized["variables"]) == set(COLUMNS)
            and all(row["count"] == testing * horizon for row in standardized["variables"].values())
            and len(standardized["horizons"]) == horizon
            and all(row["count"] == testing * channels for row in standardized["horizons"]),
            "Rust standardized metric element coverage differs")
    return dict(_metrics(overall["mse"], overall["mae"]), best_epoch=best_epoch, epochs=n,
                test_windows=testing, test_elements=overall["count"],
                train_seconds=sum(row["train_seconds"] for row in performance),
                validation_seconds=sum(row["validation_seconds"] for row in performance),
                checkpoint_seconds=sum(row["checkpoint_seconds"] for row in performance), test_seconds=test["seconds"])


def verify_cell(engine, directory, cell, config, expected_source):
    """Validate a settled formal run and return its standardized metrics."""
    require(engine in ENGINES and cell["dataset"] in DATASETS and cell["horizon"] in HORIZONS
            and cell["seed"] in SEEDS and cell["channels"] == len(COLUMNS)
            and config["data"]["protocol_id"] == "ett-lsf-v1" and config["data"]["target_columns"] == COLUMNS,
            "unsupported formal ETT cell")
    origins = _ett_origins(cell["dataset"], cell["horizon"])
    require(cell["counts"] == list(map(len, origins)), "frozen window counts differ from the ETT split")
    return (_verify_python(Path(directory), cell, config, origins, expected_source) if engine == "python"
            else _verify_rust(Path(directory), cell, config, expected_source["rust"]))


def compare_matrix(entries):
    """Compute the unchanged protocol threshold against the independent Python reference."""
    expected = {(engine, dataset, horizon, seed) for engine in ENGINES for dataset in DATASETS
                for horizon in HORIZONS for seed in SEEDS}
    index = {}
    for entry in entries:
        cell, row = entry["cell"], entry["result"]
        key = tuple(cell[name] for name in ("engine", "dataset", "horizon", "seed"))
        require(key in expected and key not in index, f"unexpected or duplicate formal cell: {key}")
        index[key] = _metrics(row["mse"], row["mae"])
    require(index.keys() == expected, f"ETT coverage is {len(index)}/96")
    rows = []
    for dataset in DATASETS:
        for horizon in HORIZONS:
            for metric in ("mse", "mae"):
                python, rust = ([index[engine, dataset, horizon, seed][metric] for seed in SEEDS]
                                for engine in ("python", "rust"))
                python_mean, rust_mean = statistics.fmean(python), statistics.fmean(rust)
                python_std, rust_std = statistics.pstdev(python), statistics.pstdev(rust)
                threshold = max(2 * python_std, 0.02 * abs(python_mean))
                difference = abs(rust_mean - python_mean)
                rows.append(dict(dataset=dataset, horizon=horizon, metric=metric, python=python, rust=rust,
                    python_mean=python_mean, rust_mean=rust_mean, python_std=python_std, rust_std=rust_std,
                    threshold=threshold, difference=difference, passed=difference <= threshold))
    return dict(passed=all(row["passed"] for row in rows), rows=rows, ddof=0, seed_order=list(SEEDS),
                reference="independent_python", protocol="ett-lsf-v1", coverage=len(index))
