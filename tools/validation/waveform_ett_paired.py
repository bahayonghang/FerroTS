"""Freeze and execute the approved paired-random-input WaveForM ETT96."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import datetime as dt
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import sys
import threading
import tomllib

import numpy as np

from p3_acceptance import command_env, execute
from p3_budget import Budget
import waveform_ett as native
from waveform_ett import artifacts, key, read_json, require, save, sha256, verify_artifacts
from waveform_ett_paired_results import verify_paired_cell
from waveform_ett_results import compare_matrix


ROOT = native.ROOT
DEVICES = native.DEVICES
PROTOCOL = "ett-lsf-v1-paired-rng-v1"
APPROVAL = dict(native.APPROVAL, stage="waveform-ett96-paired-rng-v1", gpu_seconds=15 * 3600)
REFERENCE = ROOT / "tools/reference/run_waveform_paired.py"
EXPORT_SOURCE = ROOT / "tools/validation/waveform_rng_export.rs"
EXPORT_TARGET = native.BUILD_TARGET / "debug/examples/waveform_rng_export"
EXPORT_BUILD = ROOT / "runs/waveform-development/paired-freeze-build-attempt-001/build.json"
REFERENCE_FILES = (*native.REFERENCE_FILES, REFERENCE.name)
RESULTS_SOURCE = Path(__file__).with_name("waveform_ett_paired_results.py")
NATIVE_SUITE = ROOT / "runs/waveform-acceptance/20261207-ett-attempt-001"
NATIVE_SHA = "0c9553d8bff7281529d59f16b85cbae672858bf2cd3eda57fbab54cfbeacf1cd"


def unit(cell):
    return f"{cell['dataset']}-h{cell['horizon']}-s{cell['seed']}"


def immutable_copy(source, destination):
    shutil.copy2(source, destination)
    destination.chmod(0o500)


def rng_identity(info, name, horizon):
    return dict(exporter_sha256=info["exporter_sha256"], data_sha256=info["data"][name]["sha256"],
                config_sha256=info["profiles"][f"{name}-{horizon}"]["config_sha256"],
                source_sha256=info["source"]["source_sha256"], protocol=PROTOCOL)


def expected_source(info):
    return dict(rust=info["source"]["source_sha256"], environment=info["environment"],
                python={name: info["inputs"][str(REFERENCE.with_name(name))]["sha256"] for name in REFERENCE_FILES})


def check_original():
    original = native.load(NATIVE_SUITE)
    report = read_json(NATIVE_SUITE / "ett-comparison.json")
    require(sha256(NATIVE_SUITE / "suite.json") == NATIVE_SHA
            and sum(row["passed"] for row in report["rows"]) == 28 and not report["passed"], "native baseline differs")
    paths = sorted((NATIVE_SUITE / "entries").glob("*.json"))
    entries = [native.entry(NATIVE_SUITE, original, path) for path in paths]
    require(compare_matrix(entries) == report, "native baseline report differs from its 96 frozen receipts")
    paths.extend(NATIVE_SUITE / name for name in ("suite.json", "preflight.json", "ett-comparison.json", "ett-final.json", "budget.json"))
    return original, artifacts(paths), {unit(entry["cell"]): entry for entry in entries if entry["cell"]["engine"] == "rust"}


def check_diagnostic_anchor(directory, case, seed):
    if case.rsplit("-s", 1)[0] not in ("ETTm1-h96", "ETTh2-h336"):
        return
    diagnostics = ROOT / "runs/waveform-development" / ("ett-rng-replay-attempt-001" if seed == 2021 else "ett-rng-replay-attempt-002")
    earlier = diagnostics / "schedule" / (case.rsplit("-s", 1)[0] if seed == 2021 else case)
    from safetensors.numpy import load_file

    expected, actual = (load_file(path / "initial.safetensors") for path in (earlier, directory))
    require(expected.keys() == actual.keys() and all(np.array_equal(expected[name], actual[name]) for name in expected)
            and all(sha256(directory / file) == sha256(earlier / file) for file in ("order-1.bin", "masks-1.bin")),
            f"{case} initial weights or first random inputs differ from CUDA diagnostics")


def prepare_rng(suite, info, budget, cell, previous):
    name, horizon, seed = (cell[field] for field in ("dataset", "horizon", "seed"))
    case = unit(cell)
    directory = suite / "rng" / case
    directory.mkdir()
    windows = info["profiles"][f"{name}-{horizon}"]["counts"][0]
    env = command_env(suite)
    env["CUDA_VISIBLE_DEVICES"] = ""
    command = [info["exporter"], "prepare", str(directory), str(horizon), str(windows), str(seed)]
    result = budget.run(command, gpus=(), label=f"prepare-{case}", cwd=ROOT, env=env, capture_output=True,
                        text=True, timeout=120)
    (directory / "prepare.stdout").write_text(result.stdout, encoding="utf-8")
    (directory / "prepare.stderr").write_text(result.stderr, encoding="utf-8")
    require(result.returncode == 0, f"random input preparation failed: {case}")
    first = json.loads(result.stdout)
    order, masks = (directory / file for file in ("order-1.bin", "masks-1.bin"))
    table = read_json(directory / "epoch-orders.json")
    require(set(table) == set(map(str, range(1, 101))) and all(len(digest) == 64 for digest in table.values())
            and first == dict(epoch=1, horizon=horizon, seed=seed, train_windows=windows,
                              next_forward_id=(windows + 31) // 32, order_sha256=sha256(order),
                              masks_sha256=sha256(masks), masks_bytes=masks.stat().st_size)
            and table["1"] == first["order_sha256"], f"frozen random input export differs: {case}")
    initial, post_init = (directory / file for file in ("initial.safetensors", "post-init.json"))
    post = read_json(post_init)
    prefix = Path(previous["attempt"]) / "output/checkpoints"
    for state_path in prefix.glob("generation-*/trainer-state.json"):
        state = read_json(state_path)
        rng = read_json(state_path.with_name("rng-state.json"))
        require(rng["seed"] == seed and rng["post_init"] == post
                and state["order_sha256"] == table[str(state["epoch"])], f"{case} native RNG anchor differs")
    check_diagnostic_anchor(directory, case, seed)
    plan = directory / "plan.json"
    save(plan, dict(format_version=1, dataset=name, horizon=horizon, seed=seed, train_windows=windows,
                    identity=rng_identity(info, name, horizon), epoch_orders=table,
                    initial=dict(path=str(initial), sha256=sha256(initial)),
                    post_init=dict(path=str(post_init), sha256=sha256(post_init)),
                    first_epoch={field: first[field] for field in ("order_sha256", "masks_sha256")}))
    old_cell = dict(previous["cell"], **rng_identity(info, name, horizon), rng_plan_sha256=sha256(plan))
    cfg = Path(info["profiles"][f"{name}-{horizon}"]["config"])
    verify_paired_cell("rust", Path(previous["attempt"]) / "output", old_cell, tomllib.loads(cfg.read_text()),
                       dict(rust=info["source"]["source_sha256"]), plan)
    return dict(path=str(plan), sha256=sha256(plan), prepare_budget=result.budget_run)


def data_profiles(suite):
    known = {row["path"]: row["sha256"] for row in tomllib.loads(
        (ROOT / "docs/datasets/manifest.toml").read_text())["file"]}
    data, profiles = {}, {}
    for name in native.DATASETS:
        dataset = native.load_dataset(name)
        require(dataset.sha256 == known[dataset.path] and len(dataset.columns) == 7, f"data identity differs: {name}")
        data[name] = dict(path=dataset.path, sha256=dataset.sha256, columns=dataset.columns,
                          mean=dataset.mean.tolist(), scale=dataset.scale.tolist(), train_rows=dataset.train_rows)
        for horizon in native.HORIZONS:
            path = native.config_path(suite, name, horizon)
            path.write_text(native.model_config(dataset, horizon), encoding="utf-8")
            profiles[f"{name}-{horizon}"] = dict(config=str(path), config_sha256=sha256(path),
                                                counts=list(map(len, dataset.origins(horizon))))
    return data, profiles


def preflight(suite, info, budget):
    doctors = []
    for gpu in range(len(DEVICES)):
        command = [info["binary"], "doctor", "--device", f"cuda:{gpu}", "--training-smoke-test"]
        receipt, output = execute(suite, info, f"doctor-{gpu}", command, budget, gpus=(gpu,))
        require(f"source_sha256: {info['source']['source_sha256']}" in output and "build_features: cuda" in output,
                "frozen production binary source or CUDA feature differs")
        doctors.append(receipt)
    profiles = {}
    for name, spec in info["profiles"].items():
        receipt, output = execute(suite, info, f"data-{name}", [info["binary"], "data", "inspect", "--config", spec["config"],
                                                              "--cache-dir", str(suite / "cache")], budget)
        report = json.loads(output)
        audit = report["window_audit"]
        expected = info["data"][name.split("-")[0]]
        columns = report["scaler"]["columns"]
        require(report["window_counts"] == spec["counts"] and audit["all_same_segment"] and audit["all_target_split"]
                and audit["checked"] == sum(spec["counts"]) and report["cache"]["source_sha256"] == expected["sha256"]
                and [column["name"] for column in columns] == expected["columns"]
                and all(column["count"] == expected["train_rows"] for column in columns), f"data profile differs: {name}")
        for field in ("mean", "scale"):
            np.testing.assert_allclose([column[field] for column in columns], expected[field], atol=1e-9, rtol=1e-10)
        profiles[name] = dict(audit=audit, receipt=receipt)
    budget.check()
    save(suite / "preflight.json", dict(passed=True, suite_sha256=sha256(suite / "suite.json"),
                                       doctors=doctors, profiles=profiles, rng_plans=len(info["rng"])))


def freeze(suite):
    cards = native.check_environment()
    old, evidence, previous = check_original()
    require(EXPORT_TARGET.is_file(), "build the Rust training RNG exporter first")
    build = read_json(EXPORT_BUILD)
    require(build["source_sha256"] == sha256(EXPORT_SOURCE) and build["binary_sha256"] == sha256(EXPORT_TARGET)
            and build["runtime_source_sha256"] == old["source"]["source_sha256"], "Rust RNG exporter build identity differs")
    verify_artifacts(build["logs"])
    suite.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name in ("bin", "entries", "configs", "commands", "tmp", "cuda-cache", "rng"):
        (suite / name).mkdir()
    binary, exporter = suite / "bin/ferrots", suite / "bin/waveform_rng_export"
    immutable_copy(Path(old["binary"]), binary)
    immutable_copy(EXPORT_TARGET, exporter)
    require(sha256(binary) == old["binary_sha256"], "frozen Rust binary differs from the audited build")
    data, profiles = data_profiles(suite)
    info = dict(format_version=1, scope="ETT96", model="waveform", protocol=PROTOCOL, approval=APPROVAL,
                approval_origin="User approved paired ETT96 freeze and training, 15 GPU hours and 30 GiB",
                source=native.source_snapshot(), original=evidence, binary=str(binary), binary_sha256=sha256(binary),
                exporter=str(exporter), exporter_sha256=sha256(exporter), data=data, profiles=profiles, matrix=native.matrix(),
                physical_gpus=cards, environment=native.reference_environment(), created_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    with closing(Budget(suite, APPROVAL, native.BUILD_TARGET, create=True)) as budget:
        try:
            info["rng"] = {unit(cell): prepare_rng(suite, info, budget, cell, previous[unit(cell)])
                           for cell in info["matrix"] if cell["engine"] == "rust"}
            require(len(info["rng"]) == 48 and len(info["matrix"]) == 96, "frozen paired matrix incomplete")
            paired_protocol = ROOT / ".trellis/tasks/10-13-waveform/research/paired-protocol.md"
            inputs = [Path(__file__), RESULTS_SOURCE, REFERENCE, EXPORT_SOURCE, EXPORT_BUILD, paired_protocol]
            inputs.extend(Path(path) for path in build["logs"])
            inputs.extend(native.identity_inputs())
            inputs.extend((suite / "configs").glob("*.toml"))
            # Bind plans directly. Their initial weight and post-init bytes are verified when consumed.
            inputs.extend(Path(item["path"]) for item in info["rng"].values())
            info["inputs"] = artifacts(inputs)
            info["rng_artifacts"] = artifacts([path for path in (suite / "rng").rglob("*") if path.is_file()])
            save(suite / "suite.json", info)
            preflight(suite, info, budget)
        except BaseException as error:
            budget.cancel(f"paired preflight: {type(error).__name__}: {error}")
            raise


def load(suite):
    info = read_json(suite / "suite.json")
    gate = read_json(suite / "preflight.json")
    require(info["protocol"] == PROTOCOL and info["approval"] == APPROVAL and info["matrix"] == native.matrix()
            and info["physical_gpus"] == native.check_environment() and info["environment"] == native.reference_environment()
            and info["source"]["source_sha256"] == native.source_snapshot()["source_sha256"]
            and gate["passed"] and gate["suite_sha256"] == sha256(suite / "suite.json")
            and set(gate["profiles"]) == set(info["profiles"]) and gate["rng_plans"] == len(info["rng"]) == 48,
            "paired frozen source, environment, approval or preflight differs")
    verify_artifacts(info["inputs"])
    verify_artifacts(info["rng_artifacts"])
    verify_artifacts(info["original"])
    ledger = read_json(suite / "budget.json")["commands"]
    for record in info["rng"].values():
        require(record["prepare_budget"] in ledger and record["prepare_budget"]["returncode"] == 0,
                "frozen RNG export has no successful budget receipt")
    for receipt in (*gate["doctors"], *(value["receipt"] for value in gate["profiles"].values())):
        require(receipt["budget"] in ledger and receipt["exit_code"] == 0
                and read_json(Path(receipt["directory"]) / "receipt.json") == receipt, "frozen preflight receipt differs")
        verify_artifacts(receipt["files"])
    for field in ("binary", "exporter"):
        require(sha256(Path(info[field])) == info[field + "_sha256"], f"frozen {field} changed")
    for item in info["data"].values():
        require(sha256(ROOT / item["path"]) == item["sha256"], "frozen dataset changed")
    return info


def command_lines(suite, info, cell, attempt):
    if cell["engine"] == "rust":
        return native.cell_commands(suite, info, cell, attempt)
    return [[sys.executable, str(REFERENCE), "--dataset", cell["dataset"], "--horizon", str(cell["horizon"]),
             "--seed", str(cell["seed"]), "--output", str(attempt / "output"), "--device", cell["device"],
             "--expected-gpu-uuid", cell["uuid"], "--expected-data-sha256", cell["data_sha256"],
             "--rng-plan", info["rng"][unit(cell)]["path"], "--expected-rng-plan-sha256", cell["rng_plan_sha256"],
             "--exporter", info["exporter"]]]


def bound_cell(info, case, gpu):
    config = info["profiles"][f"{case['dataset']}-{case['horizon']}"]
    identity = rng_identity(info, case["dataset"], case["horizon"])
    return dict(case, **identity, counts=config["counts"], channels=7, gpu=gpu, uuid=DEVICES[gpu],
                rng_plan_sha256=info["rng"][unit(case)]["sha256"],
                device="cuda:0" if case["engine"] == "python" else f"cuda:{gpu}")


def verify_output(suite, info, cell, attempt, receipts):
    require(attempt.parent == suite / "attempts" / key(cell), "attempt leaves its assigned directory")
    require([receipt["command"] for receipt in receipts] == command_lines(suite, info, cell, attempt), "formal command differs")
    ledger = read_json(suite / "budget.json")["commands"]
    for index, receipt in enumerate(receipts):
        native.verify_receipt(receipt, suite, cell, require_gpu_observed=index == 0)
        require(receipt["budget"] in ledger, "formal command is absent from its cumulative budget")
    profile = info["profiles"][f"{cell['dataset']}-{cell['horizon']}"]
    return verify_paired_cell(cell["engine"], attempt / "output", cell, tomllib.loads(Path(profile["config"]).read_text()),
                              expected_source(info), Path(info["rng"][unit(cell)]["path"]))


def entry(suite, info, path):
    value = read_json(path)
    cell = value["cell"]
    case = next((row for row in info["matrix"] if key(row) == path.stem), None)
    require(case is not None and key(cell) == path.stem and type(cell["gpu"]) is int and 0 <= cell["gpu"] < len(DEVICES)
            and cell == bound_cell(info, case, cell["gpu"])
            and value["suite_sha256"] == sha256(suite / "suite.json"), "formal paired entry identity differs")
    verify_artifacts(value["files"])
    require(verify_output(suite, info, cell, Path(value["attempt"]), value["receipts"]) == value["result"],
            "formal paired result differs from output")
    return value


def run_cell(suite, info, budget, case, gpu):
    verify_artifacts(info["inputs"])
    cell = bound_cell(info, case, gpu)
    label = key(cell)
    parent = suite / "attempts" / label
    parent.mkdir(parents=True, exist_ok=True)
    attempt = parent / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    attempt.mkdir()
    mask = cell["uuid"] if cell["engine"] == "python" else None
    phases = ("train-test",) if mask else ("train", "evaluate")
    receipts = []
    for number, (phase, cmd) in enumerate(zip(phases, command_lines(suite, info, cell, attempt), strict=True)):
        receipt, _ = execute(suite, info, f"{label}-{phase}", cmd, budget, gpus=(gpu,),
                             observe=number == 0, cuda_visible_devices=mask)
        receipts.append(receipt)
    result = verify_output(suite, info, cell, attempt, receipts)
    files = artifacts([path for path in (attempt / "output").rglob("*") if path.is_file()])
    verify_artifacts(info["inputs"])
    budget.check()
    value = dict(cell=cell, result=result, attempt=str(attempt), receipts=receipts, files=files, suite_sha256=sha256(suite / "suite.json"))
    save(attempt / "candidate.json", value)
    save(suite / "entries" / f"{label}.json", value)
    print(f"ACCEPTED {label} {cell['uuid']}", flush=True)


def run(suite):
    info = load(suite)
    with closing(Budget(suite, APPROVAL, native.BUILD_TARGET)) as budget:
        published = {path.stem: entry(suite, info, path) for path in sorted((suite / "entries").glob("*.json"))}
        jobs = Queue()
        for case in info["matrix"]:
            if key(case) not in published:
                jobs.put(case)
        stopped = threading.Event()

        def worker(gpu):
            while not stopped.is_set():
                try:
                    case = jobs.get_nowait()
                except Empty:
                    return
                try:
                    run_cell(suite, info, budget, case, gpu)
                except BaseException as error:
                    stopped.set()
                    budget.cancel(f"{key(case)}: {type(error).__name__}: {error}")
                    raise

        executor = ThreadPoolExecutor(max_workers=len(DEVICES))
        try:
            for future in [executor.submit(worker, gpu) for gpu in range(len(DEVICES))]:
                future.result()
            verified = [entry(suite, info, path) for path in sorted((suite / "entries").glob("*.json"))]
            require(len(verified) == 96, "formal paired ETT96 incomplete")
            verify_artifacts(info["original"])
            verify_artifacts(info["rng_artifacts"])
            _, original_evidence, _ = check_original()
            require(original_evidence == info["original"], "native baseline no longer matches the freeze")
            original = read_json(NATIVE_SUITE / "ett-comparison.json")
            comparison = compare_matrix(verified)
            old = {(row["dataset"], row["horizon"], row["metric"]): row["threshold"] for row in original["rows"]}
            for row in comparison["rows"]:
                row["native_threshold"] = old[row["dataset"], row["horizon"], row["metric"]]
                row["within_native_threshold"] = row["difference"] <= row["native_threshold"]
            comparison.update(reference="independent_python_paired_random_inputs", paired_protocol=PROTOCOL,
                              native_comparison_sha256=sha256(NATIVE_SUITE / "ett-comparison.json"))
            budget.check()
            save(suite / "ett-comparison.json", comparison)
            save(suite / "ett-final.json", dict(completed=True, ett_runs=len(verified), alignment_passed=comparison["passed"],
                 budget=dict(gpu_seconds_used=budget.state["gpu_seconds_used"], disk_peak_bytes=budget.state["disk_peak_bytes"]),
                 suite_sha256=sha256(suite / "suite.json")))
            require(comparison["passed"], "paired ETT alignment gate failed; original and paired thresholds retained")
        except BaseException as error:
            stopped.set()
            budget.cancel(f"paired controller: {type(error).__name__}: {error}")
            raise
        finally:
            executor.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "freeze-run"))
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    suite = args.suite.resolve()
    require(suite.parent == NATIVE_SUITE.parent and suite != NATIVE_SUITE, "use a dedicated paired WaveForM suite")
    native.install_signal_handlers()
    if args.action != "run":
        freeze(suite)
    if args.action != "freeze":
        run(suite)


if __name__ == "__main__":
    main()
