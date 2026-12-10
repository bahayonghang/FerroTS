"""Verify formal WaveForM Weather evidence against its paired random-input plan."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import struct
import tomllib

from p1_acceptance import bundle_at, read_json, require, sha256
from waveform_ett_paired_results import _digest, _verify_masks, _verify_order, _verify_rust_rng
from waveform_ett_results import BATCH, ENGINES, HORIZONS, LR, MAX_EPOCHS, PATIENCE, SEEDS
from waveform_ett_results import _batches, _count, _lr, _metrics, _number, _selection

DATASET = "Weather"
DATA_PROTOCOL = "custom-lsf-v1"
PROTOCOL = "custom-lsf-v1-weather-paired-rng-v1"
# The replacement characters are present in the frozen Weather CSV header.
COLUMNS = ["p (mbar)", "T (degC)", "Tpot (K)", "Tdew (degC)", "rh (%)", "VPmax (mbar)", "VPact (mbar)",
           "VPdef (mbar)", "sh (g/kg)", "H2OC (mmol/mol)", "rho (g/m**3)", "wv (m/s)", "max. wv (m/s)",
           "wd (deg)", "rain (mm)", "raining (s)", "SWDR (W/m�)", "PAR (�mol/m�/s)", "max. PAR (�mol/m�/s)",
           "Tlog (degC)", "OT"]
SPLIT = dict(kind="rows", train_end=36887, validation_end=42157, test_end=52696)


def _weather_origins(horizon):
    train, validation, end = [SPLIT[key] for key in ("train_end", "validation_end", "test_end")]
    return [range(start, stop - horizon + 1) for start, stop in ((96, train), (train, validation), (validation, end))]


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
    require(receipt["purpose"] == "formal_weather" and receipt["status"] == "completed"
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
            and test["protocol_id"] == DATA_PROTOCOL and test["model"] == "waveform" and test["seed"] == cell["seed"]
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


def _read_plan(path, cell, source):
    plan = read_json(path)
    plan_sha = sha256(path)
    identity = {name: cell[name] for name in ("data_sha256", "config_sha256", "exporter_sha256", "source_sha256")}
    require(plan_sha == cell["rng_plan_sha256"] and plan["format_version"] == 1
            and all(plan[name] == cell[name] for name in ("dataset", "horizon", "seed"))
            and plan["train_windows"] == cell["counts"][0]
            and plan["identity"] == dict(identity, protocol=PROTOCOL)
            and identity["source_sha256"] == source["rust"] and all(map(_digest, identity.values())),
            "paired RNG plan identity differs from the frozen cell")
    orders = plan["epoch_orders"]
    require(set(orders) == {str(i) for i in range(1, MAX_EPOCHS + 1)}
            and all(map(_digest, orders.values()))
            and plan["first_epoch"]["order_sha256"] == orders["1"]
            and _digest(plan["first_epoch"]["masks_sha256"]), "paired RNG plan epoch anchors differ")
    for name in ("initial", "post_init"):
        artifact = plan[name]
        path = Path(artifact["path"])
        require(path.is_absolute() and _digest(artifact["sha256"]) and sha256(path) == artifact["sha256"],
                f"paired RNG plan {name} artifact differs")
    post_init = read_json(Path(plan["post_init"]["path"]))
    require(post_init["format_version"] == 1 and post_init["algorithm"] == "mt19937-pytorch-cpu-v1"
            and type(post_init["index"]) is int and 0 <= post_init["index"] <= 624
            and len(post_init["words"]) == 624
            and all(type(word) is int and 0 <= word < 2**32 for word in post_init["words"]),
            "paired RNG post-init state is invalid")
    return plan, plan_sha, post_init


def _verify_python_rng(directory, cell, config, result, plan, plan_sha, plan_path):
    receipt = read_json(directory / "receipt.json")
    evidence = receipt["paired_rng"]
    require(receipt["paired_rng_plan_sha256"] == plan_sha
            and Path(receipt["paired_rng_plan_path"]) == plan_path
            and sha256(directory / "rng-plan.json") == plan_sha
            and evidence["identity"] == plan["identity"]
            and evidence["initial_sha256"] == plan["initial"]["sha256"]
            and evidence["post_init_sha256"] == plan["post_init"]["sha256"]
            and evidence["exporter_sha256"] == plan["identity"]["exporter_sha256"]
            and Path(evidence["exporter_path"]).is_absolute()
            and evidence["resume_supported"] is False
            and evidence["checkpoint_shuffle_rng"] == "placeholder_not_used",
            "paired Python RNG receipt differs from the frozen plan")
    rng = directory / "rng"
    require(sha256(rng / "initial.safetensors") == plan["initial"]["sha256"]
            and sha256(rng / "post-init.json") == plan["post_init"]["sha256"],
            "paired Python initialization artifacts differ")
    windows = plan["train_windows"]
    batches = (windows + BATCH - 1) // BATCH
    tail = windows - (batches - 1) * BATCH
    lookback, levels = config["window"]["lookback"], config["model"]["levels"]
    require((lookback, levels, cell["channels"]) == (96, 3, len(COLUMNS)), "paired Python mask layout differs")
    bands = (12, 48, 24, 12)
    full_bytes = (batches - 1) * sum(BATCH * cell["channels"] * band // 8 for band in bands)
    tail_bits = [tail * cell["channels"] * band for band in bands]
    masks_bytes = full_bytes + sum((bits + 7) // 8 for bits in tail_bits)
    epochs = read_json(directory / "epochs.json")
    for prefix, suffix in (("order", "bin"), ("masks", "bin"), ("export", "json")):
        expected = {f"{prefix}-{i}.{suffix}" for i in range(1, result["epochs"] + 1)}
        require({path.name for path in rng.glob(f"{prefix}-*.{suffix}")} == expected,
                f"paired Python {prefix} evidence epoch coverage differs")
    for i, row in enumerate(epochs, 1):
        order_sha = plan["epoch_orders"][str(i)]
        masks_sha = row["masks_sha256"]
        require(row["order_sha256"] == order_sha and _digest(masks_sha)
                and (i != 1 or masks_sha == plan["first_epoch"]["masks_sha256"])
                and row["masks_bytes"] == masks_bytes and row["first_forward_id"] == (i - 1) * batches
                and row["next_forward_id"] == i * batches,
                f"paired Python RNG accounting differs at epoch {i}")
        exported = read_json(rng / f"export-{i}.json")
        require(exported == dict(epoch=i, horizon=cell["horizon"], seed=cell["seed"], train_windows=windows,
                                 next_forward_id=i * batches, order_sha256=order_sha, masks_sha256=masks_sha,
                                 masks_bytes=masks_bytes), f"paired Python generator receipt differs at epoch {i}")
        _verify_order(rng / f"order-{i}.bin", order_sha, windows, i)
        _verify_masks(rng / f"masks-{i}.bin", masks_sha, full_bytes, tail_bits, i)


def verify_paired_cell(engine, directory, cell, config, expected_source, rng_plan_path):
    """Verify the complete Weather run and return its standardized test metrics."""
    horizon = cell["horizon"]
    data = config["data"]
    require(engine in ENGINES and cell["engine"] == engine and cell["dataset"] == DATASET and horizon in HORIZONS
            and cell["seed"] in SEEDS and cell["channels"] == len(COLUMNS) and data["protocol_id"] == DATA_PROTOCOL
            and data["path"] == "data/weather/weather.csv" and data["input_columns"] == data["target_columns"] == COLUMNS
            and data["sort"] == data["duplicates"] == "preserve" and data["split"] == SPLIT
            and config["window"] == dict(lookback=96, horizon=horizon, gap=0, stride=1), "unsupported formal Weather cell")
    origins = _weather_origins(horizon)
    require(cell["counts"] == list(map(len, origins)), "frozen window counts differ from the Weather split")
    directory, plan_path = Path(directory), Path(rng_plan_path).resolve()
    plan, plan_sha, post_init = _read_plan(plan_path, cell, expected_source)
    if engine == "python":
        result = _verify_python(directory, cell, config, origins, expected_source)
        _verify_python_rng(directory, cell, config, result, plan, plan_sha, plan_path)
    else:
        result = _verify_rust(directory, cell, config, expected_source["rust"])
        _verify_rust_rng(directory, cell, result, plan, post_init)
    return result


def compare_matrix(entries):
    """Compute the unchanged protocol threshold against the independent Python reference."""
    expected = {(engine, DATASET, horizon, seed) for engine in ENGINES
                for horizon in HORIZONS for seed in SEEDS}
    index = {}
    for entry in entries:
        cell, row = entry["cell"], entry["result"]
        key = tuple(cell[name] for name in ("engine", "dataset", "horizon", "seed"))
        require(key in expected and key not in index, f"unexpected or duplicate formal cell: {key}")
        index[key] = _metrics(row["mse"], row["mae"])
    require(index.keys() == expected, f"ETT coverage is {len(index)}/24")
    rows = []
    for horizon in HORIZONS:
        for metric in ("mse", "mae"):
            python, rust = ([index[engine, DATASET, horizon, seed][metric] for seed in SEEDS]
                            for engine in ("python", "rust"))
            python_mean, rust_mean = statistics.fmean(python), statistics.fmean(rust)
            python_std, rust_std = statistics.pstdev(python), statistics.pstdev(rust)
            threshold = max(2 * python_std, 0.02 * abs(python_mean))
            difference = abs(rust_mean - python_mean)
            rows.append(dict(dataset=DATASET, horizon=horizon, metric=metric, python=python, rust=rust,
                python_mean=python_mean, rust_mean=rust_mean, python_std=python_std, rust_std=rust_std,
                threshold=threshold, difference=difference, passed=difference <= threshold))
    return dict(passed=all(row["passed"] for row in rows), rows=rows, ddof=0, seed_order=list(SEEDS),
                reference="independent_python_paired_random_inputs", protocol=PROTOCOL, coverage=len(index))
