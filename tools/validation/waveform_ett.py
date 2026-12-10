"""Freeze and execute the approved WaveForM ETT stage with cumulative accounting."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import datetime as dt
from importlib import metadata
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import signal
import sys
import threading
import tomllib

from p1_acceptance import artifacts, read_json, sha256, source_snapshot, verify_artifacts
from p3_acceptance import execute, gpu_inventory
from p3_budget import Budget
from waveform_preflight import ROOT, model_config, load_dataset
from waveform_ett_results import verify_cell, compare_matrix

DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
HORIZONS = (96, 192, 336, 720)
SEEDS = (2021, 2022, 2023)
ENGINES = ("rust", "python")
REFERENCE_FILES = ("waveform.py", "waveform_data.py", "run_waveform.py", "uv.lock", "pyproject.toml")
DEVICES = ("GPU-685c4c16-3a40-a06c-2c83-8321973130b0", "GPU-d6a853fe-086b-e654-d183-cc1a65aa9c27")
LIMIT_BYTES = 30 * 2**30
APPROVAL = dict(stage="waveform-ett", runs=96, gpu_seconds=190 * 3600, disk_bytes=LIMIT_BYTES,
                disk_stop_bytes=LIMIT_BYTES * 85 // 100, gpu_uuids=list(DEVICES),
                precision_environment={"NVIDIA_TF32_OVERRIDE": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
REFERENCE = ROOT / "tools/reference/run_waveform.py"
BUILD_TARGET = ROOT / "target/linux-cuda"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def install_signal_handlers():
    def stop(signum, _frame):
        raise InterruptedError(f"ETT controller signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)


def save(path, data):
    """Only publish a complete JSON record, with its directory synced."""
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def key(cell):
    return f"{cell['engine']}-{cell['dataset']}-h{cell['horizon']}-s{cell['seed']}"


def matrix():
    # Put paired runs next to each other and keep the order reproducible.
    return [dict(engine=engine, dataset=name, horizon=horizon, seed=seed) for name in DATASETS
            for horizon in HORIZONS for seed in SEEDS for engine in ENGINES]


def config_path(suite, name, horizon):
    return suite / "configs" / f"{name}-h{horizon}.toml"


def identity_inputs():
    validation = ROOT / "tools/validation"
    reference = ROOT / "tools/reference"
    research = ROOT / ".trellis/tasks/10-13-waveform/research"
    paths = [ROOT / "docs/datasets/manifest.toml", research / "protocol.md",
             research / "development-budget.md", Path(__file__), REFERENCE]
    paths.extend(validation / name for name in ("waveform_ett_results.py", "waveform_preflight.py",
                 "p3_budget.py", "p3_acceptance.py", "gpu_observer.py", "p1_acceptance.py", "p3_smoke.py",
                 "p2_acceptance.py", "p2_quality.py"))
    paths.extend(reference / name for name in REFERENCE_FILES)
    paths.extend(sorted((validation / "tests").glob("test_waveform*.py")))
    paths.extend(sorted((ROOT / "crates").glob("*/tests/**/*.rs")))
    return paths


def check_environment():
    require(Path(sys.prefix).resolve() == (ROOT / "tools/reference/.venv").resolve()
            and Path(sys.executable).resolve() == (ROOT / "tools/reference/.venv/bin/python").resolve(),
            "run with the locked reference environment")
    return gpu_inventory(APPROVAL)


def reference_environment():
    import numpy as np
    import torch

    return dict(python=sys.version, torch=str(torch.__version__), torch_sha=torch.version.git_version,
                cuda=torch.version.cuda, numpy=np.__version__, interpreter_sha256=sha256(Path(sys.executable).resolve()),
                packages={dist.metadata["Name"]: dist.version for dist in metadata.distributions()})


def expected_source(info):
    return dict(rust=info["source"]["source_sha256"], environment=info["environment"],
                python={name: info["inputs"][str(REFERENCE.with_name(name))]["sha256"]
                        for name in REFERENCE_FILES})


def freeze(suite):
    import numpy as np

    cards = check_environment()
    source = source_snapshot()
    binary = BUILD_TARGET / "debug/ferrots"
    require(binary.is_file() and len(matrix()) == 96, "CUDA binary or ETT matrix missing")
    suite.mkdir(parents=True, mode=0o700, exist_ok=False)
    for directory in ("bin", "entries", "configs", "commands", "tmp", "cuda-cache"):
        (suite / directory).mkdir()
    frozen = suite / "bin/ferrots"
    shutil.copy2(binary, frozen)
    os.chmod(frozen, 0o500)
    known = {row["path"]: row["sha256"] for row in tomllib.loads(
             (ROOT / "docs/datasets/manifest.toml").read_text())["file"]}
    data_ids, profiles = {}, {}
    for name in DATASETS:
        dataset = load_dataset(name)
        require(dataset.sha256 == known[dataset.path] and len(dataset.columns) == 7,
                f"dataset manifest differs: {name}")
        data_ids[name] = {"path": dataset.path, "sha256": dataset.sha256, "columns": dataset.columns,
                          "mean": dataset.mean.tolist(), "scale": dataset.scale.tolist(),
                          "train_rows": dataset.train_rows}
        for horizon in HORIZONS:
            path = config_path(suite, name, horizon)
            path.write_text(model_config(dataset, horizon), encoding="utf-8")
            profiles[f"{name}-{horizon}"] = dict(config=str(path), config_sha256=sha256(path),
                counts=[len(origins) for origins in dataset.origins(horizon)])
    inputs = artifacts(identity_inputs() + sorted((suite / "configs").glob("*.toml")))
    info = dict(format_version=1, scope="ETT96", model="waveform", approval=APPROVAL,
        approval_origin="User explicitly approved frozen ETT96 and 190 GPU hours / 30 GiB in the task session",
        source=source, inputs=inputs, binary=str(frozen), binary_sha256=sha256(frozen),
        data=data_ids, profiles=profiles, matrix=matrix(), physical_gpus=cards,
        environment=reference_environment(), created_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save(suite / "suite.json", info)
    with closing(Budget(suite, APPROVAL, BUILD_TARGET, create=True)) as budget:
        try:
            doctors = []
            for gpu in range(len(DEVICES)):
                command = [str(frozen), "doctor", "--device", f"cuda:{gpu}", "--training-smoke-test"]
                receipt, output = execute(suite, info, f"doctor-{gpu}", command, budget, gpus=(gpu,))
                require(f"source_sha256: {source['source_sha256']}" in output and "build_features: cuda" in output,
                        "suite binary is not a CUDA build of the current runtime source")
                doctors.append(receipt)
            audits = {}
            for profile, spec in profiles.items():
                command = [str(frozen), "data", "inspect", "--config", spec["config"],
                           "--cache-dir", str(suite / "cache")]
                receipt, output = execute(suite, info, f"data-{profile}", command, budget)
                report = json.loads(output)
                audit = report["window_audit"]
                name = profile.split("-")[0]
                require(report["window_counts"] == spec["counts"] and audit["all_same_segment"]
                        and audit["all_target_split"] and audit["checked"] == sum(spec["counts"])
                        and report["cache"]["source_sha256"] == data_ids[name]["sha256"],
                        f"frozen data profile differs: {profile}")
                expected = data_ids[name]
                columns = report["scaler"]["columns"]
                require([c["name"] for c in columns] == expected["columns"]
                        and all(c["count"] == expected["train_rows"] for c in columns),
                        f"frozen scaler columns/fit rows differ: {profile}")
                for field in ("mean", "scale"):
                    np.testing.assert_allclose([c[field] for c in columns], expected[field], atol=1e-9, rtol=1e-10)
                audits[profile] = receipt
            budget.check()
            save(suite / "preflight.json", dict(passed=True, suite_sha256=sha256(suite / "suite.json"),
                                               doctors=doctors, profiles=audits))
        except BaseException as error:
            budget.cancel(f"freeze preflight: {type(error).__name__}: {error}")
            raise


def load(suite):
    cards = check_environment()
    info = read_json(suite / "suite.json")
    preflight = read_json(suite / "preflight.json")
    source = source_snapshot()
    require(info["matrix"] == matrix() and info["approval"] == APPROVAL
        and info["physical_gpus"] == cards and info["source"]["source_sha256"] == source["source_sha256"]
        and info["environment"] == reference_environment()
        and preflight["passed"] and preflight["suite_sha256"] == sha256(suite / "suite.json"),
        "frozen suite, approval, or runtime identity changed")
    verify_artifacts(info["inputs"])
    require(sha256(Path(info["binary"])) == info["binary_sha256"], "frozen CUDA binary changed")
    for record in info["data"].values():
        require(sha256(ROOT / record["path"]) == record["sha256"], "ETT dataset changed")
    return info


def verify_receipt(receipt, suite, cell, *, require_gpu_observed=False):
    run = receipt["budget"]
    require(receipt["exit_code"] == run["returncode"] == 0 and run["status"] == "finished"
            and receipt["suite_sha256"] == sha256(suite / "suite.json")
            and run["command"] == receipt["command"] and run["gpus"] == [cell["gpu"]]
            and run["gpu_uuids"] == [cell["uuid"]], "command receipt is not a successful GPU reservation")
    require(read_json(Path(receipt["directory"]) / "receipt.json") == receipt, "command receipt changed")
    verify_artifacts(receipt["files"])
    if require_gpu_observed:
        process = run.get("observed_compute_by_gpu", {}).get(cell["uuid"], {})
        require(process.get("pgid") == run["pgid"], "training ownership was not observed")


def cell_commands(suite, info, cell, attempt):
    directory = attempt / "output"
    name, horizon, seed, device = (cell[field] for field in ("dataset", "horizon", "seed", "device"))
    if cell["engine"] == "rust":
        cfg = info["profiles"][f"{name}-{horizon}"]["config"]
        return [
            [info["binary"], "train", "--config", cfg, "--device", device, "--seed", str(seed),
             "--cache-dir", str(suite / "cache"), "--output-root", str(attempt), "--run-id", directory.name],
            [info["binary"], "evaluate", "--checkpoint", str(directory / "best"), "--device", device,
             "--cache-dir", str(suite / "cache"), "--output", str(directory / "evaluation.json")],
        ]
    return [[sys.executable, str(REFERENCE), "ett", "--dataset", name, "--horizon", str(horizon),
             "--seed", str(seed), "--output", str(directory), "--device", device,
             "--expected-gpu-uuid", cell["uuid"], "--expected-data-sha256", cell["data_sha256"]]]


def run_cell(suite, info, budget, cell, gpu):
    name, horizon, seed = (cell[field] for field in ("dataset", "horizon", "seed"))
    profile = info["profiles"][f"{name}-{horizon}"]
    cfg = Path(profile["config"])
    config = tomllib.loads(cfg.read_text())
    require(sha256(cfg) == profile["config_sha256"], "frozen execution config changed")
    cell = dict(cell, gpu=gpu, uuid=DEVICES[gpu], data_sha256=info["data"][name]["sha256"],
                counts=profile["counts"], channels=7, device="cuda:0" if cell["engine"] == "python" else f"cuda:{gpu}")
    label = key(cell)
    attempts = suite / "attempts" / label
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = attempts / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    attempt.mkdir()
    directory = attempt / "output"
    mask = cell["uuid"] if cell["engine"] == "python" else None
    phases = ("train-test",) if mask else ("train", "evaluate")
    receipts = []
    for index, (phase, command) in enumerate(zip(phases, cell_commands(suite, info, cell, attempt), strict=True)):
        receipt, _ = execute(suite, info, f"{label}-{phase}", command, budget, gpus=(gpu,),
                             observe=index == 0, cuda_visible_devices=mask)
        verify_receipt(receipt, suite, cell, require_gpu_observed=index == 0)
        receipts.append(receipt)
    result = verify_cell(cell["engine"], directory, cell, config, expected_source(info))
    files = artifacts([p for p in directory.rglob("*") if p.is_file()])
    verify_artifacts(info["inputs"])
    budget.check()
    entry = dict(cell=cell, result=result, attempt=str(attempt), receipts=receipts, files=files,
                 suite_sha256=sha256(suite / "suite.json"))
    save(attempt / "candidate.json", entry)
    save(suite / "entries" / f"{label}.json", entry)
    print(f"ACCEPTED {label} {cell['uuid']}", flush=True)


def entry(suite, info, path):
    value = read_json(path)
    cell = value["cell"]
    frozen = next((candidate for candidate in info["matrix"] if key(candidate) == path.stem), None)
    require(frozen is not None and key(cell) == path.stem
            and all(cell[k] == v for k, v in frozen.items())
            and value["suite_sha256"] == sha256(suite / "suite.json"), "entry identity differs")
    profile = info["profiles"][f"{cell['dataset']}-{cell['horizon']}"]
    require(type(cell["gpu"]) is int and 0 <= cell["gpu"] < len(DEVICES)
            and cell["uuid"] == DEVICES[cell["gpu"]] and cell["counts"] == profile["counts"]
            and cell["channels"] == 7 and cell["data_sha256"] == info["data"][cell["dataset"]]["sha256"],
            "entry differs from its frozen workload")
    attempt = Path(value["attempt"])
    require(attempt.parent == suite / "attempts" / path.stem, "entry leaves its assigned attempts directory")
    verify_artifacts(value["files"])
    require([receipt["command"] for receipt in value["receipts"]] == cell_commands(suite, info, cell, attempt),
            "entry commands differ from their frozen workload")
    ledger = read_json(suite / "budget.json")["commands"]
    for index, receipt in enumerate(value["receipts"]):
        verify_receipt(receipt, suite, cell, require_gpu_observed=index == 0)
        require(receipt["budget"] in ledger, "entry command absent from the cumulative budget ledger")
    expected = verify_cell(cell["engine"], attempt / "output", cell,
        tomllib.loads(Path(profile["config"]).read_text()), expected_source(info))
    require(expected == value["result"], "entry results differ from verified outputs")
    return value


def run(suite):
    info = load(suite)
    with closing(Budget(suite, APPROVAL, BUILD_TARGET)) as budget:
        published = {path.stem: entry(suite, info, path) for path in sorted((suite / "entries").glob("*.json"))}
        jobs = Queue()
        for cell in info["matrix"]:
            if key(cell) not in published:
                jobs.put(cell)
        stopped = threading.Event()

        def worker(gpu):
            while not stopped.is_set():
                try:
                    cell = jobs.get_nowait()
                except Empty:
                    return
                try:
                    run_cell(suite, info, budget, cell, gpu)
                except BaseException as error:
                    stopped.set()
                    budget.cancel(f"{key(cell)}: {type(error).__name__}: {error}")
                    raise

        executor = ThreadPoolExecutor(max_workers=len(DEVICES))
        try:
            for future in [executor.submit(worker, gpu) for gpu in range(len(DEVICES))]:
                future.result()
        except BaseException as error:
            stopped.set()
            budget.cancel(f"ETT controller: {type(error).__name__}: {error}")
            raise
        finally:
            executor.shutdown()
        verified = [entry(suite, info, path) for path in sorted((suite / "entries").glob("*.json"))]
        require(len(verified) == 96, "formal ETT96 coverage is incomplete")
        budget.check()
        comparison = compare_matrix(verified)
        save(suite / "ett-comparison.json", comparison)
        save(suite / "ett-final.json", dict(completed=True, ett_runs=len(verified),
            alignment_passed=comparison["passed"], budget=dict(gpu_seconds_used=budget.state["gpu_seconds_used"],
            disk_peak_bytes=budget.state["disk_peak_bytes"]), suite_sha256=sha256(suite / "suite.json")))
        require(comparison["passed"], "ETT alignment gate failed; all entries and original thresholds retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    suite = args.suite.resolve()
    require(suite.parent == (ROOT / "runs/waveform-acceptance").resolve(),
            "use a dedicated ignored WaveForM acceptance directory")
    install_signal_handlers()
    (freeze if args.action == "freeze" else run)(suite)


if __name__ == "__main__":
    main()
