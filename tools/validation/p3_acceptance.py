"""Freeze and execute the approved Informer ETT stage with immutable attempts."""
from __future__ import annotations

import argparse
import concurrent.futures
from contextlib import closing, nullcontext
import csv
import datetime as dt
import fcntl
import json
import math
import os
import platform
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

from gpu_observer import DeviceMemoryObserver
from p1_acceptance import (ROOT, PRIVATE, PRIVATE_SHA, TSLIB_SHA, CEMENT_COUNTS,
    artifacts, bundle_at, read_json, require, sha256, source_snapshot, verify_artifacts, write_json)
from p2_acceptance import validate_epochs, verify_receipt
from p2_quality import require_environment
from p3_budget import Budget
from p3_smoke import ETT, HORIZONS, SEEDS, official_arguments

UPSTREAM = ROOT / "tools/reference/.cache/Time-Series-Library"
RERUN_FREE_BYTES = 100 * 2**30
OFFICIAL_CUDA_SCOPE = "single-physical-uuid"
GPU1_FIRST_CELL = ("official", "ETTh1", 192, 2021)


def ett_approval(path, suite):
    approval = read_json(path)
    require(approval["format_version"] == 1 and approval["phase"] == "ett"
            and approval["suite"] == suite.relative_to(ROOT).as_posix()
            and approval["ett_runs"] == len(matrix()) and approval["authorization"].strip(),
            "approval does not cover this ETT suite")
    for key in ("gpu_seconds", "disk_bytes", "disk_stop_bytes"):
        require(type(approval[key]) is int and approval[key] > 0, f"invalid approval {key}")
    require(approval["disk_stop_bytes"] < approval["disk_bytes"]
            and len(approval["gpu_uuids"]) == len(set(approval["gpu_uuids"])) == 2,
            "invalid disk reserve or GPU mapping")
    return approval


def gpu_inventory(approval):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,driver_version",
         "--format=csv,noheader"], text=True, timeout=5)
    rows = [[value.strip() for value in row] for row in csv.reader(output.splitlines())]
    cards = [dict(index=int(index), uuid=uuid, pci_bus_id=pci, name=name, driver=driver)
             for index, uuid, pci, name, driver in rows if index in ("0", "1")]
    require([card["index"] for card in cards] == [0, 1]
            and [card["uuid"] for card in cards] == approval["gpu_uuids"],
            "approved physical GPU identity differs")
    require(cards[0]["pci_bus_id"] < cards[1]["pci_bus_id"]
            and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ",".join(approval["gpu_uuids"]),
            "approved CUDA logical mapping differs")
    for key, value in approval["precision_environment"].items():
        require(os.environ.get(key) == value, f"approved environment differs: {key}")
    return cards


def command_env(suite):
    return dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                TMPDIR=str(suite / "tmp"), CUDA_CACHE_PATH=str(suite / "cuda-cache"))


def config_path(name, horizon):
    return f"configs/engineering/informer-cement-h{horizon}.toml" if name == "cement" else f"configs/reference/informer/{ETT[name]}-h{horizon}.toml"


def key_for(engine, name, horizon, seed):
    return f"{engine}-{name}-h{horizon}-s{seed}"


def matrix(cement=False):
    if cement:
        return [("rust", "cement", h, s) for h in CEMENT_COUNTS for s in SEEDS]
    return [(engine, name, h, s) for name in ETT for h in HORIZONS for s in SEEDS for engine in ("official", "rust")]


def context(suite):
    suite = (ROOT / suite).resolve()
    require(suite.is_relative_to(ROOT / "runs/p3-acceptance") and suite != ROOT / "runs/p3-acceptance", "P3 suite must be inside runs/p3-acceptance")
    info = read_json(suite / "suite.json")
    require(info["upstream_sha"] == TSLIB_SHA and info["formal_runs"] == 105 and info["ddof"] == 0, "suite protocol changed")
    require(source_snapshot()["source_sha256"] == info["source"]["source_sha256"], "runtime changed; use a new suite")
    verify_artifacts(info["inputs"])
    verify_artifacts(info["binary_files"])
    if "approval_file_sha256" in info:
        path = suite / "budget-approval.json"
        require(sha256(path) == info["approval_file_sha256"]
                and ett_approval(path, suite) == info["approval"], "frozen approval differs")
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip() == TSLIB_SHA, "upstream changed")
    require(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=UPSTREAM, text=True).strip(), "upstream dirty")
    return suite, info


def gate(suite, name, value):
    value["suite_sha256"] = sha256(suite / "suite.json")
    write_json(suite / (name + ".json"), value)
    return value


def checked_gate(suite, info, name):
    value = read_json(suite / (name + ".json"))
    require(value["passed"] and value["suite_sha256"] == sha256(suite / "suite.json"), "missing or stale gate: " + name)
    for receipt in value.get("receipts", []):
        verify_receipt(receipt, info, suite)
    if value.get("artifacts"):
        verify_artifacts(value["artifacts"])
    return value


def freeze(suite, binary, approval_file):
    import torch
    suite = (ROOT / suite).resolve()
    require(suite.is_relative_to(ROOT / "runs/p3-acceptance") and suite != ROOT / "runs/p3-acceptance", "invalid P3 suite path")
    require_environment()
    require(torch.__version__ == "2.14.0+cu130" and torch.version.git_version == "08187d9e0fba026dc8217405802ab5381dc88d90"
            and torch.version.cuda == "13.0", "torch pin differs")
    precision = dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    require(precision == dict(matmul_tf32=False, cudnn_tf32=True, cudnn_benchmark=False,
            cudnn_deterministic=False, deterministic_algorithms=False), "official precision defaults differ")
    approval = ett_approval(approval_file, suite)
    cards = gpu_inventory(approval)
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True, timeout=5)
    require(not any(uuid in active for uuid in approval["gpu_uuids"]),
            "approved GPUs must be idle before freezing")
    binary = (ROOT / binary).resolve()
    source = source_snapshot()
    require(source["code_sha"] == approval["repository_head"]
            and source["source_sha256"] == approval["source_sha256"]
            and sha256(binary) == approval["binary_sha256"], "approved runtime or CLI differs")
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip() == TSLIB_SHA
            and not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                                            cwd=UPSTREAM, text=True).strip(), "pinned TSLib changed")
    manifest = tomllib.loads((ROOT / "docs/datasets/manifest.toml").read_text())
    data = {}
    for item in manifest["file"]:
        path = ROOT / item["path"]
        require(path.stat().st_size == item["bytes"] and sha256(path) == item["sha256"], "public fingerprint differs")
        data[item["path"]] = item["sha256"]
    require(PRIVATE.stat().st_size == 1068005224 and sha256(PRIVATE) == PRIVATE_SHA, "private fingerprint differs")
    data[str(PRIVATE.relative_to(ROOT))] = PRIVATE_SHA
    paths = [ROOT / config_path(n, h) for n in ETT for h in HORIZONS]
    paths += [ROOT / config_path("cement", h) for h in CEMENT_COUNTS]
    for folder in ("tools/validation", "tools/reference"):
        paths += list((ROOT / folder).glob("*.py"))
    paths += list((ROOT / "tools/validation/tests").glob("test_*.py"))
    paths += [p for p in (ROOT / "crates").rglob("*.rs") if "tests" in p.relative_to(ROOT).parts]
    paths += [p for p in (ROOT / "tests/fixtures").rglob("*") if p.is_file()]
    paths += [ROOT / "docs/results/p1-cement-baselines.md", ROOT / "docs/results/p2-itransformer-cement.md",
              ROOT / "tools/reference/uv.lock", ROOT / "tools/reference/pyproject.toml"]
    require(shutil.disk_usage(ROOT).free > RERUN_FREE_BYTES, "approved disk allowance is unavailable")
    suite.mkdir(parents=True, exist_ok=False)
    approval_copy = suite / "budget-approval.json"
    frozen = suite / "bin/ferrots"
    doctors = []
    with closing(Budget(suite, approval, Path(os.environ["CARGO_TARGET_DIR"]),
                        create=True, quality_root=ROOT)) as budget:
        shutil.copyfile(approval_file, approval_copy)
        require(ett_approval(approval_copy, suite) == approval, "approval changed during freeze")
        for directory in ("tmp", "cuda-cache"):
            (suite / directory).mkdir()
        # The formal commands use this suite-owned copy through completion.
        frozen.parent.mkdir()
        shutil.copy2(binary, frozen)
        require(sha256(frozen) == approval["binary_sha256"], "copied CLI identity differs")
        for card in cards:
            device = f"cuda:{card['index']}"
            log = suite / f"preflight-doctor-{card['index']}.log"
            with log.open("x", encoding="utf-8") as out:
                result = budget.run([str(frozen), "doctor", "--device", device], gpus=(card["index"],),
                                    label=f"freeze-doctor-{card['index']}", cwd=ROOT, env=command_env(suite),
                                    stdout=out, stderr=subprocess.STDOUT)
            body = log.read_text()
            require(result.returncode == 0 and f"requested_device: {device}" in body
                    and f"source_sha256: {source['source_sha256']}" in body and "build_features: cuda" in body,
                    f"binary CUDA preflight differs: {device}")
            doctors.append(log)
        budget.check()
    info = dict(format_version=1, model="informer", upstream_sha=TSLIB_SHA, source=source,
        formal_runs=105, ddof=0, seeds=list(SEEDS), horizons=list(HORIZONS), devices=["cuda:0", "cuda:1"],
        approval=approval, approval_file_sha256=sha256(approval_copy),
        inputs=artifacts(paths), data=data, binary_files=artifacts([frozen]), binary=str(frozen),
        environment=dict(os=platform.platform(), python=sys.version, torch=torch.__version__, torch_sha=torch.version.git_version,
            cuda=torch.version.cuda, gpus=[card["name"] for card in cards], physical_gpus=cards,
            precision=precision, official_cuda_scope=OFFICIAL_CUDA_SCOPE),
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), free_bytes=shutil.disk_usage(ROOT).free)
    write_json(suite / "suite.json", info)
    context(suite)
    gate(suite, "preflight", dict(passed=True, data_fingerprints=data, artifacts=artifacts(doctors)))
    print(json.dumps(dict(suite=str(suite), source=source["source_sha256"], status="frozen", formal_entries=0)), flush=True)


def execute(suite, info, key, command, budget, *, gpus=(), observe=False, cuda_visible_devices=None):
    directory = suite / "commands" / key / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True, exist_ok=False)
    stdout, stderr = directory / "stdout.log", directory / "stderr.log"
    record = dict(key=key, command=command, exit_code=None,
                  started_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                  source_sha256=info["source"]["source_sha256"], suite_sha256=sha256(suite / "suite.json"),
                  directory=str(directory))
    env = command_env(suite)
    if cuda_visible_devices is not None:
        require(len(gpus) == 1 and cuda_visible_devices == info["approval"]["gpu_uuids"][gpus[0]],
                "isolated CUDA visibility differs from the reservation")
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        record["cuda_visible_devices"] = cuda_visible_devices
    started = time.perf_counter()
    print(f"START {key}", flush=True)
    try:
        with DeviceMemoryObserver(directory / "memory", gpus[0]) if observe else nullcontext():
            with stdout.open("x", encoding="utf-8") as out, stderr.open("x", encoding="utf-8") as err:
                result = budget.run(command, gpus=gpus, label=key, cwd=ROOT, env=env,
                                    stdout=out, stderr=err)
        record.update(exit_code=result.returncode, budget=result.budget_run)
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record.update(ended_at=dt.datetime.now(dt.timezone.utc).isoformat(), elapsed_s=time.perf_counter()-started,
                      files=artifacts([p for p in directory.rglob("*") if p.is_file()]))
        write_json(directory / "receipt.json", record)
        print(f"END {key} exit={record['exit_code']} seconds={record['elapsed_s']:.3f}", flush=True)
    require(record["exit_code"] == 0, f"command failed; original evidence retained in {directory}")
    if observe:
        memory = read_json(directory / "memory/device-memory.json")
        require(memory["samples"] > 0 and memory["peak_used_mib"] is not None and not memory["errors"],
                "device memory observation failed")
    return record, stdout.read_text(encoding="utf-8")


def quality(suite, info, name, budget):
    if (suite / (name + ".json")).exists():
        return checked_gate(suite, info, name)
    cargo = require_environment()
    receipts = []
    commands = [
        ("fmt", [cargo, "fmt", "--all", "--check"]),
        ("clippy", [cargo, "clippy", "--workspace", "--all-targets", "--features", "cuda", "--locked", "--", "-D", "warnings"]),
        ("workspace", [cargo, "test", "--workspace", "--features", "cuda", "--locked"]),
        ("doctor", [info["binary"], "doctor", "--device", "cuda:0", "--training-smoke-test"]),
        ("python", [sys.executable, "-m", "unittest", "discover", "-s", "tools/validation/tests", "-p", "test_*.py"]),
        ("task", [sys.executable, ".trellis/scripts/task.py", "validate", "09-28-p3-informer"]),
        ("privacy", ["bash", "tools/check_private_data.sh"]), ("diff", ["git", "diff", "--check"])]
    counts = {}
    for key, command in commands:
        gpus = {"workspace": (0, 1), "doctor": (0,)}.get(key, ())
        receipt, output = execute(suite, info, name + "-" + key, command, budget, gpus=gpus)
        receipts.append(receipt)
        if key == "workspace":
            results = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored", output)
            require(results and all(int(f) == int(i) == 0 for _, f, i in results), "failed/ignored CUDA workspace tests")
            counts["rust"] = sum(int(p) for p, _, _ in results)
        if key == "python":
            log = Path(receipt["directory"]) / "stderr.log"
            text = output + log.read_text()
            match = re.search(r"Ran (\d+) tests", text)
            require(match and re.search(r"^OK$", text, re.M) and "skipped=" not in text, "Python test count/result missing")
            counts["python"] = int(match[1])
    invalid_command = [info["binary"], "doctor", "--device", "cuda:9"]
    invalid_log = suite / (name + "-invalid-device.log")
    with invalid_log.open("x", encoding="utf-8") as out:
        invalid = budget.run(invalid_command, label=name + "-invalid-device", cwd=ROOT,
                             env=command_env(suite), stdout=out, stderr=subprocess.STDOUT)
    text = invalid_log.read_text()
    require(invalid.returncode != 0 and "requested_device: cuda:9" in text and "device initialization" in text, "invalid CUDA device did not fail explicitly")
    rejection = suite / (name + "-invalid-device.json")
    write_json(rejection, dict(command=invalid_command, exit_code=invalid.returncode, output=text, expected_failure=True))
    return gate(suite, name, dict(passed=True, counts=counts, receipts=receipts, artifacts=artifacts([rejection, invalid_log])))


def data_gate(suite, info, budget):
    if (suite / "data-gate.json").exists():
        return checked_gate(suite, info, "data-gate")
    reports, receipts = {}, []
    expected = {r["name"]: r for r in read_json(ROOT / "tests/fixtures/p1/ett.json")["datasets"]}
    for name, horizons in [*[(n, HORIZONS) for n in ETT], ("cement", CEMENT_COUNTS)]:
        for horizon in horizons:
            config = config_path(name, horizon)
            receipt, output = execute(suite, info, f"data-{name}-{horizon}", [info["binary"], "data", "inspect", "--config", config, "--cache-dir", str(suite / "cache")], budget)
            report = json.loads(output)
            audit = report["window_audit"]
            require(audit["all_same_segment"] and audit["all_target_split"] and audit["checked"] == sum(report["window_counts"]), "window leakage")
            cfg = tomllib.loads((ROOT / config).read_text())
            require(report["cache"]["source_sha256"] == info["data"][cfg["data"]["path"]], "data identity differs")
            counts = CEMENT_COUNTS[horizon] if name == "cement" else [expected[name]["counts"][str(horizon)][k] for k in ("train", "val", "test")]
            require(report["window_counts"] == counts, "window coverage differs")
            if name != "cement":
                for col, mean, scale in zip(report["scaler"]["columns"], expected[name]["mean"], expected[name]["scale"]):
                    require(abs(col["mean"] - mean) < 1e-9 and abs(col["scale"] - scale) < 1e-9, "train scaler differs")
            else:
                require(len(report["scaler"]["columns"]) == 18 and all(c["count"] == 303009 for c in report["scaler"]["columns"]), "private scaler coverage differs")
                if horizon != 15:
                    require(report["scaler"] == reports["cement-15"]["scaler"], "private scaler changes with horizon")
            reports[f"{name}-{horizon}"] = report
            receipts.append(receipt)
    return gate(suite, "data-gate", dict(passed=True, reports=reports, cache_dir=str(suite / "cache"), receipts=receipts))


def validate_config(actual, name, horizon, seed, device):
    expected = tomllib.loads((ROOT / config_path(name, horizon)).read_text())
    require(actual["model"] == expected["model"] and actual["window"] == expected["window"], "model/window profile differs")
    for key, value in expected["data"].items():
        if key == "missing":
            require(all(actual["data"][key].get(k) == v for k, v in value.items()), "missing policy differs")
        else:
            require(actual["data"].get(key) == value, "data profile differs: " + key)
    for key, value in dict(expected["train"], seed=seed, device=device).items():
        require(actual["train"].get(key, False if key == "drop_last" else None) == value, "training profile differs: " + key)
    require(not actual["data"].get("future_known_columns"), "unexpected future numeric values")


def verify_entry(entry, suite, info):
    identity = entry["identity"]
    engine, name, horizon, seed = (identity[k] for k in ("engine", "dataset", "horizon", "seed"))
    require((engine, name, horizon, seed) in matrix(name == "cement"), "invalid matrix cell")
    require(identity["model"] == "informer" and identity["device"] in info["devices"] and identity["source_sha256"] == info["source"]["source_sha256"], "entry identity differs")
    require(identity["config_sha256"] == info["inputs"][str(ROOT / config_path(name, horizon))]["sha256"], "entry config identity differs")
    verify_artifacts(entry["artifacts"])
    gpu = int(identity["device"][-1])
    if "approval_file_sha256" in info:
        require(identity["gpu_uuid"] == info["approval"]["gpu_uuids"][gpu],
                "entry GPU UUID differs")
        for receipt in entry["receipts"]:
            reservation = receipt["budget"]
            require(reservation["gpus"] == [gpu]
                    and reservation["gpu_uuids"] == [identity["gpu_uuid"]]
                    and reservation["command"] == receipt["command"], "receipt GPU assignment differs")
        training = entry["receipts"][0]["budget"]
        observed = training.get("observed_compute_by_gpu", {}).get(identity["gpu_uuid"], {})
        require(observed.get("uuid") == identity["gpu_uuid"]
                and observed.get("pgid") == training["pgid"], "training GPU ownership was not observed")
    for receipt in entry["receipts"]:
        verify_receipt(receipt, info, suite)
    run = Path(entry["run"])
    require(run.is_relative_to(suite / engine), "run outside its suite")
    counts = read_json(suite / "data-gate.json")["reports"][f"{name}-{horizon}"]["window_counts"]
    cfg = tomllib.loads((ROOT / config_path(name, horizon)).read_text())
    channels = len(cfg["data"]["target_columns"])
    epochs = [json.loads(line) for line in (run / "performance.jsonl").read_text().splitlines()]
    if engine == "rust":
        require(identity["binary_sha256"] == info["binary_files"][info["binary"]]["sha256"], "entry binary identity differs")
        expected_command = [info["binary"], "train", "--config", config_path(name, horizon), "--seed", str(seed), "--device", identity["device"],
            "--cache-dir", str(suite / "cache"), "--output-root", str(run.parent), "--run-id", run.name]
        require(entry["receipts"][0]["command"] == expected_command, "Rust executed command differs")
        require(entry["receipts"][1]["command"] == [info["binary"], "evaluate", "--checkpoint", str(run / "best"), "--device", identity["device"], "--output", str(run / "evaluation.json")], "evaluation command differs")
        actual = tomllib.loads((run / "resolved-config.toml").read_text())
        validate_config(actual, name, horizon, seed, identity["device"])
        summary, evaluation = entry["summary"], entry["evaluation"]
        require(summary == read_json(run / "train-summary.json") and evaluation == read_json(run / "evaluation.json"), "Rust output changed")
        best = validate_epochs(summary["epochs"], counts[0], horizon, channels)
        require(summary["model"] == evaluation["model"] == "informer" and summary["best_epoch"] == best["epoch"], "selection/model differs")
        require(summary["access"]["windows"] == [counts[0] * len(epochs), counts[1] * len(epochs), 0], "training accesses test or misses windows")
        require(summary["source_sha256"] == identity["source_sha256"] and summary["data_sha256"] == evaluation["data_sha256"] == info["data"][cfg["data"]["path"]], "Rust provenance differs")
        require(evaluation["seed"] == seed and evaluation["windows"] == counts[2] and evaluation["metrics"]["standardized"]["overall"]["count"] == counts[2] * horizon * channels, "Rust test coverage differs")
        require(evaluation["sampling_policy"] == "evaluation-split-batch-v1" and evaluation["batch_size"] == 32 and evaluation["split"] == 2, "evaluation sampling identity differs")
        best_dir = bundle_at(run)
        manifest = read_json(best_dir / "manifest.json")
        require(manifest["format_version"] == 2 and manifest["upstream_sha"] == TSLIB_SHA and manifest["epoch"] == best["epoch"]
            and manifest["provenance"]["source_sha256"] == identity["source_sha256"] and evaluation["checkpoint_sha256"] == sha256(best_dir / "manifest.json"), "best checkpoint differs")
        if "approval_file_sha256" in info:
            recorded_gpu = manifest["provenance"]["environment"]["gpu_uuid_and_driver"].split(",")[0]
            require(recorded_gpu == identity["gpu_uuid"], "checkpoint physical GPU differs")
        require((best_dir / "buffers.safetensors").stat().st_size > 0 and read_json(bundle_at(run, "last") / "trainer-state.json")["phase"] == "complete", "buffers/end state missing")
        require(len(epochs) == len(summary["epochs"]), "performance coverage differs")
        for row, epoch in zip(epochs, summary["epochs"]):
            require(all(row[k] == epoch[k] for k in ("epoch", "training_windows", "train_seconds", "validation_seconds", "steady_windows", "steady_seconds")), "performance differs from epoch")
    else:
        import numpy as np
        result = read_json(run / "receipt.json")
        require(result == entry["result"] and result["status"] == "completed" and result["exit_code"] == 0 and result["seed"] == seed and result["upstream_sha"] == TSLIB_SHA, "official exit/source/seed differs")
        require(result["wrapper_sha256"] == info["inputs"][str(ROOT / "tools/reference/run_informer.py")]["sha256"] and result["data_sha256"] == info["data"][cfg["data"]["path"]], "official wrapper/data differs")
        verify_artifacts({str(UPSTREAM / p): {"sha256": h, "bytes": (UPSTREAM / p).stat().st_size} for p, h in result["source_hashes"].items()})
        verify_artifacts({str(run / p): value for p, value in result["artifacts"].items()})
        isolated = info["environment"].get("official_cuda_scope") == OFFICIAL_CUDA_SCOPE
        logical_gpu = 0 if isolated else gpu
        if isolated:
            require(entry["receipts"][0]["cuda_visible_devices"] == identity["gpu_uuid"],
                    "official CUDA visibility differs from its physical GPU")
        arguments = official_arguments(name, horizon, key_for(engine, name, horizon, seed))
        arguments[arguments.index("--gpu") + 1] = str(logical_gpu)
        arguments[arguments.index("--root_path") + 1] = str(ROOT / "data/ETT-small") + os.sep
        arguments += ["--checkpoints", str(run / "checkpoints") + os.sep]
        require(result["arguments"] == arguments, "official arguments differ")
        resolved = read_json(run / "resolved-args.json")
        require(resolved["model"] == "Informer" and resolved["use_gpu"] and resolved["gpu_type"] == "cuda" and resolved["gpu"] == logical_gpu and not resolved["use_amp"] and not resolved["use_multi_gpu"], "official device/precision differs")
        environment = read_json(run / "environment.json")
        require(environment["torch"] == info["environment"]["torch"] and environment["torch_sha"] == info["environment"]["torch_sha"] and environment["cuda"] == info["environment"]["cuda"] and environment["device"] == info["environment"]["gpus"][int(identity["device"][-1])], "official environment differs")
        log = (run / "stdout.log").read_text()
        for flag, count in zip(("train", "val", "test"), counts):
            require(re.search(rf"^{flag} {count}$", log, re.M), "official split differs")
        settings = re.findall(r">+testing : (.+?)<+", log)
        require(len(settings) == 1, "official result identity ambiguous")
        result_dir = run / "results" / settings[0]
        metrics = np.load(result_dir / "metrics.npy", allow_pickle=False)
        require(entry["metrics"] == dict(mae=float(metrics[0]), mse=float(metrics[1]), rmse=float(metrics[2])), "official metrics changed")
        for filename in ("pred.npy", "true.npy"):
            array = np.load(result_dir / filename, mmap_mode="r", allow_pickle=False)
            require(array.shape == (counts[2], horizon, channels) and array.dtype == np.float32, "official full test coverage differs")
            require(all(np.isfinite(array[i:i+256]).all() for i in range(0, len(array), 256)), "nonfinite official output")
        require((run / "checkpoints" / settings[0] / "checkpoint.pth").is_file(), "official best checkpoint missing")
        validate_epochs(epochs, counts[0], horizon, channels, official=True)
    require(all(math.isfinite(row["checkpoint_seconds"]) and row["checkpoint_seconds"] >= 0 for row in epochs), "checkpoint performance invalid")
    metrics = entry["metrics"] if engine == "official" else entry["evaluation"]["metrics"]["standardized"]["overall"]
    require(all(math.isfinite(metrics[k]) and metrics[k] >= 0 for k in ("mse", "mae", "rmse")), "nonfinite metrics")
    memory = read_json(Path(entry["receipts"][0]["directory"]) / "memory/device-memory.json")
    require(memory["device"] == int(identity["device"][-1]), "memory observed wrong GPU")


def run_cell(suite, info, cell, device, budget):
    engine, name, horizon, seed = cell
    key = key_for(*cell)
    destination = suite / "entries" / (key + ".json")
    if destination.exists():
        entry = read_json(destination)
        verify_entry(entry, suite, info)
        return entry
    context(suite)
    budget.check()
    run_id = key + "-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    run = suite / engine / run_id
    gpu = int(device[-1])
    identity = dict(engine=engine, dataset=name, horizon=horizon, seed=seed, model="informer", device=device,
        gpu_uuid=info["approval"]["gpu_uuids"][gpu], source_sha256=info["source"]["source_sha256"],
        config_sha256=info["inputs"][str(ROOT / config_path(name, horizon))]["sha256"])
    if engine == "rust":
        identity["binary_sha256"] = info["binary_files"][info["binary"]]["sha256"]
        command = [info["binary"], "train", "--config", config_path(name, horizon), "--seed", str(seed), "--device", device,
            "--cache-dir", str(suite / "cache"), "--output-root", str(run.parent), "--run-id", run_id]
        receipt, output = execute(suite, info, key + "-train", command, budget, gpus=(gpu,), observe=True)
        second, result = execute(suite, info, key + "-evaluate", [info["binary"], "evaluate", "--checkpoint", str(run / "best"), "--device", device, "--output", str(run / "evaluation.json")], budget, gpus=(gpu,))
        entry = dict(identity=identity, run=str(run), summary=json.loads(output), evaluation=json.loads(result), receipts=[receipt, second])
    else:
        import numpy as np
        arguments = official_arguments(name, horizon, key)
        command = [sys.executable, str(ROOT / "tools/reference/run_informer.py"), "--seed", str(seed),
                   "--output", str(run), "--", *arguments]
        receipt, _ = execute(suite, info, key, command, budget, gpus=(gpu,), observe=True,
                             cuda_visible_devices=identity["gpu_uuid"])
        log = (run / "stdout.log").read_text()
        settings = re.findall(r">+testing : (.+?)<+", log)
        require(len(settings) == 1, "official output setting missing")
        values = np.load(run / "results" / settings[0] / "metrics.npy", allow_pickle=False)
        entry = dict(identity=identity, run=str(run), result=read_json(run / "receipt.json"),
            metrics=dict(mae=float(values[0]), mse=float(values[1]), rmse=float(values[2])), receipts=[receipt])
    entry["artifacts"] = artifacts([p for p in run.rglob("*") if p.is_file()])
    # Retain a candidate even if validation fails, without counting it as an accepted cell.
    write_json(run / "candidate-entry.json", entry)
    verify_entry(entry, suite, info)
    write_json(destination, entry)
    print("ACCEPTED " + key + " " + device, flush=True)
    return entry


def run_matrix(suite, info, cells, budget):
    jobs = queue.Queue()
    stopped = threading.Event()
    for cell in cells:
        jobs.put(cell)
    def worker(device):
        while not stopped.is_set():
            try:
                cell = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                run_cell(suite, info, cell, device, budget)
            except BaseException as error:
                stopped.set()
                budget.cancel(f"{key_for(*cell)}: {type(error).__name__}: {error}")
                raise
    # Every worker owns exactly one GPU; one sequential run/evaluation at a time.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, device) for device in info["devices"]]
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
        except BaseException as error:
            stopped.set()
            budget.cancel(f"ETT dispatch stopped: {type(error).__name__}: {error}")
            raise


def entries(suite, info):
    rows = [read_json(path) for path in sorted((suite / "entries").glob("*.json"))]
    for row in rows:
        verify_entry(row, suite, info)
    return rows


def recompute(suite, info, rows, budget):
    if (suite / "recompute.json").exists():
        return checked_gate(suite, info, "recompute")
    entry = next(r for r in rows if r["identity"]["dataset"] == "cement" and r["identity"]["horizon"] == 60 and r["identity"]["seed"] == 2021)
    directory = suite / "recompute" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True, exist_ok=False)
    prediction = directory / "predictions.csv.gz"
    columns = ["窑喂料反馈", "窑头煤反馈", "分解炉内温度1反馈"]
    receipt, output = execute(suite, info, "private-three-variable-export", [info["binary"], "predict", "--checkpoint", str(Path(entry["run"]) / "best"), "--device", entry["identity"]["device"], "--columns", ",".join(columns), "--output", str(prediction)], budget, gpus=(int(entry["identity"]["device"][-1]),))
    result = json.loads(output)
    require(result["metrics"] == entry["evaluation"]["metrics"] and result["checkpoint_sha256"] == entry["evaluation"]["checkpoint_sha256"] and result["data_sha256"] == PRIVATE_SHA and result["prediction_rows"] == 18574560, "export provenance or coverage differs")
    second, _ = execute(suite, info, "private-independent-recompute", [sys.executable, str(ROOT / "tools/validation/recompute_predictions.py"), "--predictions", str(prediction), "--evaluation", str(Path(entry["run"]) / "evaluation.json"), "--columns", *columns, "--horizon", "60", "--output", str(directory / "independent.json")], budget)
    independent = read_json(directory / "independent.json")
    require(independent["passed"] and independent["rows"] == 18574560 and len(independent["checks"]) == 6, "independent recomputation failed")
    return gate(suite, "recompute", dict(passed=True, result=independent, receipts=[receipt, second], artifacts=artifacts(list(directory.iterdir()))))


def run(suite):
    from p3_reports import write_reports
    suite, info = context(suite)
    require("approval_file_sha256" in info, "execution requires a current frozen ETT budget")
    require(info["environment"]["official_cuda_scope"] == OFFICIAL_CUDA_SCOPE,
            "execution requires a frozen official device mapping")
    require_environment()
    require(gpu_inventory(info["approval"]) == info["environment"]["physical_gpus"],
            "frozen physical GPU environment differs")
    owner_lock = (suite / "executor.lock").open("a")
    fcntl.flock(owner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    owner = dict(pid=os.getpid(), phase="ett", started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        process_start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().split()[21], status="running", suite_sha256=sha256(suite / "suite.json"))
    write_json(suite / "executor.json", owner)
    budget = None
    try:
        budget = Budget(suite, info["approval"], Path(os.environ["CARGO_TARGET_DIR"]), quality_root=ROOT)
        budget.check()
        checked_gate(suite, info, "preflight")
        require(all(not path.name.startswith("rust-cement-") for path in (suite / "entries").glob("*.json")),
                "the ETT budget does not cover cement entries")
        quality(suite, info, "initial-quality", budget)
        data_gate(suite, info, budget)
        # Verify the exact previously stopped GPU1 cell before starting parallel dispatch.
        run_cell(suite, info, GPU1_FIRST_CELL, "cuda:1", budget)
        run_matrix(suite, info, [cell for cell in matrix() if cell != GPU1_FIRST_CELL], budget)
        rows = entries(suite, info)
        require(len(rows) == len(matrix()), "ETT matrix incomplete")
        budget.check()
        reports = write_reports(suite, info, rows, docs_dir=suite / "reports")
        budget.check()
        context(suite)
        passed = reports["d4"]["passed"]
        gate(suite, "ett-final", dict(passed=passed, ett_runs=len(rows),
            d4_passed=sum(row["passed"] for row in reports["d4"]["rows"]), cement_runs=0,
            elapsed_seconds=time.time() - started, artifacts=artifacts(
                [suite / "d4.json", suite / "performance.json", *sorted((suite / "reports").glob("*.md"))])))
        owner["status"] = "ett_passed_pending_independent_review" if passed else "ett_d4_failed"
        require(passed, "D4 failed; original bounds and evidence retained; cement not started")
    except BaseException as error:
        if owner["status"] == "running":
            owner["status"] = "failed"
        owner["error"] = f"{type(error).__name__}: {error}"
        if budget is not None:
            budget.cancel(owner["error"])
        raise
    finally:
        try:
            if budget is not None:
                budget.close()
        finally:
            owner["ended_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            try:
                write_json(suite / "executor.json", owner)
            finally:
                owner_lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "verify"))
    parser.add_argument("--suite", required=True)
    parser.add_argument("--cuda-bin", default="target/linux-cuda/debug/ferrots")
    parser.add_argument("--approval", type=Path, help="current ETT budget approval, required for freeze")
    args = parser.parse_args()
    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    if args.stage == "freeze":
        if args.approval is None:
            parser.error("freeze requires --approval")
        freeze(args.suite, args.cuda_bin, args.approval)
    elif args.stage == "run":
        run(args.suite)
    else:
        suite, info = context(args.suite)
        rows = entries(suite, info)
        expected = info.get("approval", {}).get("ett_runs", info["formal_runs"])
        print(json.dumps(dict(accepted=len(rows), expected=expected, suite=str(suite))))


if __name__ == "__main__":
    main()
