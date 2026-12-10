"""Qualify, freeze and run WaveForM Weather24 under the approved paired protocol."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
import threading
import time
import tomllib

import numpy as np

from p3_acceptance import command_env, execute
from p3_budget import Budget, _gpu_snapshot
import waveform_ett as native
from waveform_ett import artifacts, key, read_json, require, save, sha256, verify_artifacts
import waveform_ett_paired as ett
from waveform_ett_results import compare_matrix as compare_ett
from waveform_weather_paired_results import compare_matrix, verify_paired_cell

ROOT, DEVICES = native.ROOT, native.DEVICES
TOOLS = ROOT / "tools/validation"
PROTOCOL = "custom-lsf-v1-weather-paired-rng-v1"
CHANNELS, BANDS = 21, (12, 48, 24, 12)
LIMIT = 35 * 2**30
APPROVAL = dict(native.APPROVAL, stage="waveform-weather24-paired-rng-v1", runs=24, gpu_seconds=100 * 3600,
                disk_bytes=LIMIT, disk_stop_bytes=LIMIT * 85 // 100)
ETT_SUITE = ROOT / "runs/waveform-acceptance/20261208-ett-paired-rng-v1"
ETT_SHA = "e7a81f433911d2c525843c651ebd76d195bb87e5c633dadacbd272e710848b3f"
READINESS = ROOT / "runs/waveform-development/20261209-weather-readiness-attempt-001"
BUILD = ROOT / "runs/waveform-development/weather-paired-build-attempt-001/build.json"
REFERENCE = ROOT / "tools/reference/run_waveform_weather_paired.py"
REFERENCE_FILES = (*native.REFERENCE_FILES, REFERENCE.name)
QUAL_PY = TOOLS / "waveform_weather_qualification.py"
EXPORTER = "waveform_weather_rng_export"
QUALIFIER = "waveform_weather_qualification"


def matrix():
    return [dict(engine=engine, dataset="Weather", horizon=horizon, seed=seed)
            for horizon in native.HORIZONS for seed in native.SEEDS for engine in native.ENGINES]


def verify_ett():
    info = ett.load(ETT_SUITE)
    final = read_json(ETT_SUITE / "ett-final.json")
    require(sha256(ETT_SUITE / "suite.json") == ETT_SHA == final["suite_sha256"] and final["completed"]
            and final["ett_runs"] == 96 and final["alignment_passed"], "Weather requires the completed paired ETT gate")
    paths = sorted((ETT_SUITE / "entries").glob("*.json"))
    rows = compare_ett([ett.entry(ETT_SUITE, info, path) for path in paths])
    report = read_json(ETT_SUITE / "ett-comparison.json")
    require(rows["passed"] and report["passed"] and all(
        all(actual[k] == v for k, v in expected.items()) for expected, actual in zip(rows["rows"], report["rows"], strict=True)),
        "paired ETT saved comparison differs from independently recomputed results")
    require(ett.check_original()[1] == info["original"], "native ETT evidence differs from the paired ETT freeze")
    paths.extend(ETT_SUITE / name for name in ("suite.json", "preflight.json", "ett-final.json", "ett-comparison.json", "budget.json"))
    return info, artifacts(paths)


def data_profiles(suite):
    data = native.load_dataset("Weather")
    ready = read_json(READINESS / "preflight.json")["datasets"][data.name]
    require(data.sha256 == ready["sha256"] and data.columns == ready["columns"] and len(data.columns) == CHANNELS
            and data.train_rows == ready["train_rows"] == 36887
            and list(map(tuple, data.target_bounds)) == [(0, 36887), (36887, 42157), (42157, 52696)], "Weather identity differs")
    result = dict(path=data.path, sha256=data.sha256, columns=data.columns, mean=data.mean.tolist(),
                  scale=data.scale.tolist(), train_rows=data.train_rows)
    profiles = {}
    for horizon in native.HORIZONS:
        path = native.config_path(suite, data.name, horizon)
        proposed = native.model_config(data, horizon)
        if path.exists():
            require(path.read_text(encoding="utf-8") == proposed, f"prepared Weather-H{horizon} config changed")
        else:
            path.write_text(proposed, encoding="utf-8")
        counts = list(map(len, data.origins(horizon)))
        readback = ready["horizons"][str(horizon)]
        require(counts == readback["rust_counts"] == readback["python_counts"], f"Weather-H{horizon} windows differ")
        profiles[f"Weather-{horizon}"] = dict(config=str(path), config_sha256=sha256(path), counts=counts,
                                               tails=readback["tail_batches"])
    return {"Weather": result}, profiles


def identity(info, horizon):
    return dict(exporter_sha256=info["exporter_sha256"], data_sha256=info["data"]["Weather"]["sha256"],
                config_sha256=info["profiles"][f"Weather-{horizon}"]["config_sha256"], protocol=PROTOCOL,
                source_sha256=info["source"]["source_sha256"])


def expect_source(info):
    return dict(rust=info["source"]["source_sha256"], environment=info["environment"],
                python={name: info["inputs"][str(REFERENCE.with_name(name))]["sha256"] for name in REFERENCE_FILES})


def prepare_rng(suite, info, budget, case):
    horizon, seed = case["horizon"], case["seed"]
    directory = suite / "rng" / ett.unit(case)
    directory.mkdir()
    counts = info["profiles"][f"Weather-{horizon}"]["counts"]
    windows = counts[0]
    env = dict(command_env(suite), CUDA_VISIBLE_DEVICES="")
    command = [info["exporter"], "prepare", str(directory), str(horizon), str(windows), str(seed)]
    with (directory / "prepare.stdout").open("x") as out, (directory / "prepare.stderr").open("x") as err:
        result = budget.run(command, gpus=(), label=f"prepare-{ett.unit(case)}", cwd=ROOT, env=env, stdout=out, stderr=err, timeout=120)
    require(result.returncode == 0, f"Weather RNG preparation failed: {ett.unit(case)}")
    first, orders = (read_json(directory / name) for name in ("prepare.stdout", "epoch-orders.json"))
    order, masks = (directory / name for name in ("order-1.bin", "masks-1.bin"))
    full, tail = divmod(windows, 32)
    mask_bytes = sum(full * 32 * CHANNELS * band // 8 + (tail * CHANNELS * band + 7) // 8 for band in BANDS)
    values = np.fromfile(order, dtype="<u8")
    require(np.array_equal(np.sort(values), np.arange(windows)) and masks.stat().st_size == mask_bytes
            and set(orders) == set(map(str, range(1, 101))) and all(len(value) == 64 for value in orders.values())
            and first == dict(epoch=1, horizon=horizon, seed=seed, train_windows=windows, next_forward_id=(windows + 31) // 32,
                              order_sha256=sha256(order), masks_sha256=sha256(masks), masks_bytes=mask_bytes)
            and orders["1"] == first["order_sha256"], f"Weather order/mask coverage differs: {ett.unit(case)}")
    initial, post = (directory / name for name in ("initial.safetensors", "post-init.json"))
    require(len(read_json(post)["words"]) == 624, "Weather post-initialization RNG state differs")
    plan = directory / "plan.json"
    save(plan, dict(format_version=1, dataset="Weather", horizon=horizon, seed=seed, train_windows=windows,
                    identity=identity(info, horizon), epoch_orders=orders, initial=dict(path=str(initial), sha256=sha256(initial)),
                    post_init=dict(path=str(post), sha256=sha256(post)),
                    first_epoch={field: first[field] for field in ("order_sha256", "masks_sha256")}))
    return dict(path=str(plan), sha256=sha256(plan), prepare_budget=result.budget_run)


def qualification(suite, info, budget):
    cases = []
    for gpu, (horizon, tail) in enumerate(((96, 24), (336, 8))):
        plan = info["rng"][f"Weather-h{horizon}-s2021"]
        output = suite / "qualification" / f"Weather-h{horizon}"
        commands = ([sys.executable, str(QUAL_PY), "prepare", str(output), plan["path"]],
                    [info["qualifier"], str(output)])
        receipts = [execute(suite, info, f"qualify-{engine}-H{horizon}", list(cmd), budget, gpus=(gpu,),
                            cuda_visible_devices=DEVICES[gpu])[0] for engine, cmd in zip(("python", "rust"), commands, strict=True)]
        report = read_json(output / "rust-receipt.json")
        reference = read_json(output / "python-receipt.json")
        fixture = read_json(output / "fixture.json")
        require(report["passed"] and report["horizon"] == horizon and report["batch"] == tail
                and fixture == report["fixture"] == reference["fixture"] and fixture["plan_sha256"] == plan["sha256"]
                and reference["passed"] and reference["environment"]["gpu_uuid"] == report["cuda_visible_devices"] == DEVICES[gpu]
                and report["nvidia_tf32_override"] == "0" and report["reduced_precision_f32"] is False
                and report["graph"]["dropped_positive_edges"] > 0 and report["graph"]["dropped_nonzero_gradients"] == 0
                and report["graph"]["selected_positive_nonzero_gradients"] > 0,
                "Weather CUDA qualification, GPU or artifact identity differs")
        cases.append(dict(horizon=horizon, tail=tail, gpu_uuid=DEVICES[gpu], receipts=receipts,
                          report=report, files=artifacts([p for p in output.rglob("*") if p.is_file()])))
    budget.check()
    save(suite / "qualification.json", dict(passed=True, suite_sha256=sha256(suite / "suite.json"), cases=cases))


def copy_or_verify(source, frozen):
    if frozen.exists():
        require(sha256(source) == sha256(frozen), f"prepared binary changed: {frozen.name}")
    else:
        ett.immutable_copy(source, frozen)


def unstarted(suite, ledger):
    return (ledger["approval"] == APPROVAL and ledger["status"] == "stopped" and not ledger["commands"]
            and ledger["gpu_seconds_used"] == 0 and (ledger.get("reason") or "").startswith("foreign or unassigned GPU compute process:")
            and not (suite / "suite.json").exists() and not any((suite / "rng").iterdir()))


def reopen_unstarted(suite):
    path = suite / "budget.json"
    with (suite / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = read_json(path)
        require(unstarted(suite, ledger), "Weather only reopens a freeze stopped before any command")
        snapshot = _gpu_snapshot()
        require(list(snapshot) == list(DEVICES) and not any(snapshot.values()), "approved GPUs are still occupied")
        now = dt.datetime.now(dt.timezone.utc)
        folder = suite / "recoveries" / now.strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        archived = folder / "budget-before.json"
        with archived.open("xb") as output:
            output.write(path.read_bytes())
            output.flush()
            os.fsync(output.fileno())
        record = dict(reopened_at=now.isoformat(), before_sha256=sha256(archived), archived_budget=str(archived),
                      reason=ledger["reason"], gpus=snapshot, gpu_seconds_used=ledger["gpu_seconds_used"],
                      disk_peak_bytes_at_stop=ledger["disk_peak_bytes"])
        save(folder / "recovery.json", record)
        ledger.update(status="ready", reason=None, updated_at=now.isoformat(),
                      recovery_history=[*ledger.get("recovery_history", []), record])
        save(path, ledger)
    print(f"REOPENED unstarted Weather freeze {folder}", flush=True)


def freeze(suite, *, reopen=False):
    devices = native.check_environment()
    prior, original = verify_ett()
    builds = read_json(BUILD)
    require(builds["runtime_source_sha256"] == prior["source"]["source_sha256"], "Weather build runtime identity differs")
    verify_artifacts(builds["logs"])
    if not reopen:
        suite.mkdir(parents=True, mode=0o700, exist_ok=False)
        for name in ("bin", "configs", "entries", "commands", "rng", "tmp", "cuda-cache", "qualification"):
            (suite / name).mkdir()
    binary = suite / "bin/ferrots"
    copy_or_verify(Path(prior["binary"]), binary)
    binaries = {}
    for role, name in (("exporter", EXPORTER), ("qualifier", QUALIFIER)):
        source = TOOLS / f"{name}.rs"
        target = native.BUILD_TARGET / "debug/examples" / name
        require(builds[name]["source_sha256"] == sha256(source) and builds[name]["binary_sha256"] == sha256(target),
                f"Weather {name} build receipt differs")
        frozen = suite / "bin" / name
        copy_or_verify(target, frozen)
        binaries.update({role: str(frozen), role + "_sha256": sha256(frozen)})
    data, profiles = data_profiles(suite)
    info = dict(format_version=1, scope="Weather24", model="waveform", protocol=PROTOCOL, approval=APPROVAL,
                approval_origin="User approved Weather24 pairing, CUDA qualification, freeze and training, 100 GPU hours and 35 GiB",
                original=original, binary=str(binary), binary_sha256=sha256(binary), **binaries, data=data, profiles=profiles,
                source=native.source_snapshot(), physical_gpus=devices, environment=native.reference_environment(),
                matrix=matrix(), created_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    require(info["binary_sha256"] == prior["binary_sha256"], "Weather must use the audited production Rust build")
    if reopen:
        reopen_unstarted(suite)
    with closing(Budget(suite, APPROVAL, native.BUILD_TARGET, create=not reopen)) as budget:
        try:
            info["rng"] = {ett.unit(case): prepare_rng(suite, info, budget, case) for case in matrix() if case["engine"] == "rust"}
            paths = [Path(__file__), BUILD, QUAL_PY, TOOLS / "waveform_weather_paired_results.py",
                     TOOLS / f"{EXPORTER}.rs", TOOLS / f"{QUALIFIER}.rs",
                     ROOT / ".trellis/tasks/10-13-waveform/research/weather-stage-request.md",
                     READINESS / "preflight.json", READINESS / "weather-budget.json"]
            paths.extend(Path(path) for path in builds["logs"])
            paths.extend(REFERENCE.with_name(name) for name in REFERENCE_FILES)
            paths.extend(native.identity_inputs())
            paths.extend((suite / "configs").glob("*.toml"))
            paths.extend(Path(item["path"]) for item in info["rng"].values())
            paths.extend((suite / "recoveries").glob("*/*.json"))
            if reopen:
                paths.append(BUILD.with_name("freeze.log"))
            info["inputs"] = artifacts(paths)
            info["rng_artifacts"] = artifacts([p for p in (suite / "rng").rglob("*") if p.is_file()])
            save(suite / "suite.json", info)
            ett.preflight(suite, info, budget)
            qualification(suite, info, budget)
        except BaseException as error:
            budget.cancel(f"Weather preflight: {type(error).__name__}: {error}")
            raise


def verify_receipt(suite, ledger, receipt):
    require(receipt["budget"] in ledger and receipt["exit_code"] == receipt["budget"]["returncode"] == 0
            and receipt["suite_sha256"] == sha256(suite / "suite.json")
            and read_json(Path(receipt["directory"]) / "receipt.json") == receipt, "Weather preflight command receipt differs")
    verify_artifacts(receipt["files"])


def load(suite):
    info = read_json(suite / "suite.json")
    preflight, qualified = (read_json(suite / name) for name in ("preflight.json", "qualification.json"))
    require(info["approval"] == APPROVAL and info["matrix"] == matrix() and info["protocol"] == PROTOCOL
            and info["physical_gpus"] == native.check_environment() and info["environment"] == native.reference_environment()
            and info["source"]["source_sha256"] == native.source_snapshot()["source_sha256"]
            and all(gate["passed"] and gate["suite_sha256"] == sha256(suite / "suite.json") for gate in (preflight, qualified))
            and len(info["rng"]) == preflight["rng_plans"] == 12 and set(preflight["profiles"]) == set(info["profiles"])
            and [(case["horizon"], case["tail"]) for case in qualified["cases"]] == [(96, 24), (336, 8)],
            "Weather source, freeze, qualification or approval differs")
    for group in ("inputs", "rng_artifacts", "original"):
        verify_artifacts(info[group])
    for key in ("binary", "exporter", "qualifier"):
        require(sha256(Path(info[key])) == info[key + "_sha256"], f"Weather {key} changed")
    data = info["data"]["Weather"]
    require(sha256(ROOT / data["path"]) == data["sha256"], "Weather data changed")
    ledger = read_json(suite / "budget.json")["commands"]
    for plan in info["rng"].values():
        require(plan["prepare_budget"] in ledger and plan["prepare_budget"]["returncode"] == 0, "Weather RNG receipt missing")
    for receipt in (*preflight["doctors"], *(p["receipt"] for p in preflight["profiles"].values())):
        verify_receipt(suite, ledger, receipt)
    for case in qualified["cases"]:
        verify_artifacts(case["files"])
        for receipt in case["receipts"]:
            verify_receipt(suite, ledger, receipt)
            require(receipt["budget"]["gpu_uuids"] == [case["gpu_uuid"]], "Weather CUDA qualification GPU differs")
    return info


def cell_identity(info, case, gpu):
    horizon = case["horizon"]
    return dict(case, **identity(info, horizon), gpu=gpu, uuid=DEVICES[gpu],
                device="cuda:0" if case["engine"] == "python" else f"cuda:{gpu}", channels=CHANNELS,
                counts=info["profiles"][f"Weather-{horizon}"]["counts"], rng_plan_sha256=info["rng"][ett.unit(case)]["sha256"])


def commands(suite, info, cell, attempt):
    if cell["engine"] == "rust":
        return native.cell_commands(suite, info, cell, attempt)
    return [[sys.executable, str(REFERENCE), "--dataset", "Weather", "--horizon", str(cell["horizon"]),
             "--seed", str(cell["seed"]), "--output", str(attempt / "output"), "--device", "cuda:0",
             "--expected-gpu-uuid", cell["uuid"], "--expected-data-sha256", cell["data_sha256"],
             "--rng-plan", info["rng"][ett.unit(cell)]["path"], "--expected-rng-plan-sha256", cell["rng_plan_sha256"],
             "--exporter", info["exporter"]]]


def verify_output(suite, info, cell, attempt, receipts):
    require(attempt.parent == suite / "attempts" / key(cell)
            and [r["command"] for r in receipts] == commands(suite, info, cell, attempt), "Weather execution command differs")
    ledger = read_json(suite / "budget.json")["commands"]
    for index, receipt in enumerate(receipts):
        native.verify_receipt(receipt, suite, cell, require_gpu_observed=index == 0)
        require(receipt["budget"] in ledger, "Weather execution absent from cumulative ledger")
    config = tomllib.loads(Path(info["profiles"][f"Weather-{cell['horizon']}"]["config"]).read_text())
    return verify_paired_cell(cell["engine"], attempt / "output", cell, config, expect_source(info),
                              Path(info["rng"][ett.unit(cell)]["path"]))


def entry(suite, info, path):
    row = read_json(path)
    cell = row["cell"]
    case = next((candidate for candidate in info["matrix"] if key(candidate) == path.stem), None)
    require(case is not None and type(cell["gpu"]) is int and 0 <= cell["gpu"] < len(DEVICES)
            and cell == cell_identity(info, case, cell["gpu"]) and row["suite_sha256"] == sha256(suite / "suite.json"),
            "Weather entry identity differs")
    verify_artifacts(row["files"])
    require(row["result"] == verify_output(suite, info, cell, Path(row["attempt"]), row["receipts"]), "Weather result differs")
    return row


def run_cell(suite, info, budget, case, gpu):
    verify_artifacts(info["inputs"])
    cell = cell_identity(info, case, gpu)
    label = key(cell)
    parent = suite / "attempts" / label
    parent.mkdir(parents=True, exist_ok=True)
    attempt = parent / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    attempt.mkdir()
    phases = ("train-test",) if cell["engine"] == "python" else ("train", "evaluate")
    mask = cell["uuid"] if cell["engine"] == "python" else None
    receipts = [execute(suite, info, f"{label}-{phase}", cmd, budget, gpus=(gpu,), observe=index == 0,
                        cuda_visible_devices=mask)[0]
                for index, (phase, cmd) in enumerate(zip(phases, commands(suite, info, cell, attempt), strict=True))]
    result = verify_output(suite, info, cell, attempt, receipts)
    record = dict(cell=cell, result=result, attempt=str(attempt), receipts=receipts, suite_sha256=sha256(suite / "suite.json"),
                  files=artifacts([p for p in (attempt / "output").rglob("*") if p.is_file()]))
    verify_artifacts(info["inputs"])
    budget.check()
    save(attempt / "candidate.json", record)
    save(suite / "entries" / f"{label}.json", record)
    print(f"ACCEPTED {label} {cell['uuid']}", flush=True)


def run(suite):
    info = load(suite)
    with closing(Budget(suite, APPROVAL, native.BUILD_TARGET)) as budget:
        accepted = {p.stem: entry(suite, info, p) for p in sorted((suite / "entries").glob("*.json"))}
        jobs, stopped = Queue(), threading.Event()
        for cell in info["matrix"]:
            if key(cell) not in accepted:
                jobs.put(cell)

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
            rows = [entry(suite, info, p) for p in sorted((suite / "entries").glob("*.json"))]
            require(len(rows) == 24 and verify_ett()[1] == info["original"], "Weather coverage or prior evidence differs")
            verify_artifacts(info["rng_artifacts"])
            report = compare_matrix(rows)
            budget.check()
            save(suite / "weather-comparison.json", report)
            save(suite / "weather-final.json", dict(completed=True, weather_runs=24, alignment_passed=report["passed"],
                budget={key: budget.state[key] for key in ("gpu_seconds_used", "disk_peak_bytes")}, suite_sha256=sha256(suite / "suite.json")))
            require(report["passed"], "Weather alignment gate failed; all results retained")
        except BaseException as error:
            stopped.set()
            budget.cancel(f"Weather controller: {type(error).__name__}: {error}")
            raise
        finally:
            executor.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "wait-freeze-run"))
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    suite = args.suite.resolve()
    require(suite.parent == ETT_SUITE.parent and suite.name.endswith("weather-paired-rng-v1"), "use a dedicated Weather suite")
    native.install_signal_handlers()
    if args.action == "wait-freeze-run":
        require(unstarted(suite, read_json(suite / "budget.json")), "pending run requires the unstarted Weather freeze")
        print("WAITING for the approved Weather GPUs to become idle", flush=True)
        while True:
            snapshot = _gpu_snapshot()
            require(list(snapshot) == list(DEVICES), "approved physical GPU UUID order changed")
            if not any(snapshot.values()):
                time.sleep(3)
                if _gpu_snapshot() == snapshot:
                    try:
                        freeze(suite, reopen=True)
                        break
                    except (ValueError, RuntimeError) as error:
                        if not unstarted(suite, read_json(suite / "budget.json")) or not (
                                str(error) == "approved GPUs are still occupied"
                                or str(error).startswith("foreign or unassigned GPU compute process:")):
                            raise
                        print(f"WAITING after GPU ownership changed: {error}", flush=True)
            time.sleep(10)
        run(suite)
    elif args.action == "freeze":
        freeze(suite)
    else:
        run(suite)


if __name__ == "__main__":
    main()
