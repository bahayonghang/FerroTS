"""Continue a frozen P3 ETT matrix from committed, provenance-bound checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import signal
import sys
import threading
import time
import uuid

import p3_acceptance as p3
import p3_checkpoint_rebind as rebind
import p3_ett_recovery as recovery
import p3_rust_resume as rust
from p3_reports import write_reports

OFFICIAL = p3.ROOT / "tools/reference/run_informer_resumable.py"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def tools(suite, info, *, create=False):
    path = suite / "resume-tools.json"
    expected = dict(suite_sha256=p3.sha256(suite / "suite.json"), inputs=p3.artifacts(
        [Path(__file__), Path(recovery.__file__), Path(rust.__file__), Path(rebind.__file__), OFFICIAL]))
    if create and not path.exists():
        atomic_json(path, expected)
    p3.require(p3.read_json(path) == expected, "resumable controller/tool identity differs")
    return expected


def verify_entry(entry, suite, info):
    if "rust_resume" in entry:
        tools(suite, info)
        return rust.verify_entry(entry, suite, info)
    result = entry.get("result", {})
    if "checkpoint_wrapper_sha256" in result:
        manifest = tools(suite, info)
        p3.require(result["checkpoint_wrapper_sha256"] == manifest["inputs"][str(OFFICIAL)]["sha256"]
                   and entry["receipts"][0]["command"][1] == str(OFFICIAL),
                   "resumable official wrapper identity differs")
    return p3.verify_entry(entry, suite, info)


def entries(suite, info):
    rows = [p3.read_json(path) for path in sorted((suite / "entries").glob("*.json"))]
    for row in rows:
        verify_entry(row, suite, info)
    return rows


def official_plan(suite, key):
    plan = suite / "resume-assignments" / (key + ".json")
    return p3.read_json(plan)["device"] if plan.exists() else None


def completed_official_receipt(suite, key, device_uuid, run):
    successes = sorted((suite / "commands" / key).glob("*/receipt.json"))
    for path in reversed(successes):
        try:
            receipt = p3.read_json(path)
        except json.JSONDecodeError:
            continue
        command = receipt["command"]
        reservation = receipt.get("budget", {})
        if (receipt["exit_code"] == 0 and reservation.get("returncode") == 0
                and reservation.get("status") == "finished" and command[1] == str(OFFICIAL)
                and command[command.index("--output") + 1] == str(run)
                and receipt.get("cuda_visible_devices") == device_uuid):
            return receipt
    return None


def run_official(suite, info, cell, device, budget):
    import numpy as np

    _, dataset, horizon, seed = cell
    key = p3.key_for(*cell)
    run = suite / "official" / (key + "-resumable")
    gpu = int(device[-1])
    device_uuid = info["approval"]["gpu_uuids"][gpu]
    plan = suite / "resume-assignments" / (key + ".json")
    assignment = dict(device=device, gpu_uuid=device_uuid, suite_sha256=p3.sha256(suite / "suite.json"))
    if plan.exists():
        p3.require(p3.read_json(plan) == assignment, "official checkpoint device assignment changed")
    else:
        atomic_json(plan, assignment)
    command = [sys.executable, str(OFFICIAL), "--seed", str(seed), "--output", str(run), "--",
               *p3.official_arguments(dataset, horizon, key)]
    persisted = run / "receipt.json"
    receipt = None
    if persisted.exists() and p3.read_json(persisted)["status"] == "completed":
        receipt = completed_official_receipt(suite, key, device_uuid, run)
        if receipt is None:
            command.insert(2, "--replay-completed")
    if receipt is None:
        receipt, _ = p3.execute(suite, info, key, command, budget, gpus=(gpu,), observe=True,
                                cuda_visible_devices=device_uuid)
    settings = re.findall(r">+testing : (.+?)<+", (run / "stdout.log").read_text())
    p3.require(len(settings) == 1, "official output setting missing or duplicated")
    values = np.load(run / "results" / settings[0] / "metrics.npy", allow_pickle=False)
    return dict(identity=dict(engine="official", dataset=dataset, horizon=horizon, seed=seed,
        model="informer", device=device, gpu_uuid=device_uuid, source_sha256=info["source"]["source_sha256"],
        config_sha256=info["inputs"][str(p3.ROOT / p3.config_path(dataset, horizon))]["sha256"]),
        run=str(run), result=p3.read_json(run / "receipt.json"),
        metrics=dict(mae=float(values[0]), mse=float(values[1]), rmse=float(values[2])),
        receipts=[receipt], artifacts=p3.artifacts([p for p in run.rglob("*") if p.is_file()]))


def run_matrix(suite, info, cells, budget):
    shared = queue.Queue()
    pinned = {device: [] for device in info["devices"]}
    stopped = threading.Event()
    for cell in cells:
        key = p3.key_for(*cell)
        path = suite / "entries" / (key + ".json")
        if path.exists():
            verify_entry(p3.read_json(path), suite, info)
            continue
        candidate = rust.candidate(suite, info, cell) if cell[0] == "rust" else None
        device = candidate["device"] if candidate else (official_plan(suite, key) if cell[0] == "official" else None)
        if device:
            p3.require(device in pinned, f"checkpoint GPU is outside the frozen mapping: {key}")
            pinned[device].append((cell, candidate))
        else:
            shared.put((cell, candidate))

    def publish(job, device):
        cell, candidate = job
        key = p3.key_for(*cell)
        budget.check()
        if cell[0] == "official":
            entry = run_official(suite, info, cell, device, budget)
        else:
            entry = rust.run_cell(suite, info, cell, device, budget, candidate)
        verify_entry(entry, suite, info)
        atomic_json(suite / "entries" / (key + ".json"), entry)
        print(f"ACCEPTED {key} {device}", flush=True)

    def worker(device):
        try:
            for job in pinned[device]:
                if stopped.is_set():
                    return
                publish(job, device)
            while not stopped.is_set():
                try:
                    job = shared.get_nowait()
                except queue.Empty:
                    return
                publish(job, device)
        except BaseException as error:
            stopped.set()
            budget.cancel(f"{p3.key_for(*job[0])}: {type(error).__name__}: {error}")
            raise

    with ThreadPoolExecutor(max_workers=len(pinned)) as pool:
        futures = [pool.submit(worker, device) for device in pinned]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException as error:
            stopped.set()
            budget.cancel(f"ETT dispatch stopped: {type(error).__name__}: {error}")
            raise


def run(suite):
    suite, info = p3.context(suite)
    p3.require_environment()
    p3.require(p3.gpu_inventory(info["approval"]) == info["environment"]["physical_gpus"],
               "frozen physical GPU environment differs")
    ledger = p3.read_json(suite / "budget.json")
    prior_owner = p3.read_json(suite / "executor.json")
    if ledger["status"] != "ready" or prior_owner["status"] == "running":
        recovery.reopen(suite)
    with (suite / "executor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p3.require(not (suite / "ett-final.json").exists(), "the ETT suite already has a terminal result")
        tools(suite, info, create=True)
        started = time.monotonic()
        owner = dict(pid=os.getpid(), phase="ett", boot_id=BOOT_ID.read_text().strip(),
                     started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                     process_start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(") ", 1)[1].split()[19],
                     status="running", suite_sha256=p3.sha256(suite / "suite.json"))
        atomic_json(suite / "executor.json", owner)
        budget = None
        try:
            budget = recovery.RecoveryBudget(suite, info["approval"], Path(os.environ["CARGO_TARGET_DIR"]),
                                             quality_root=p3.ROOT)
            for name in ("preflight", "initial-quality", "data-gate"):
                p3.checked_gate(suite, info, name)
            run_matrix(suite, info, p3.matrix(), budget)
            rows = entries(suite, info)
            p3.require(len(rows) == 96 and all(x["identity"]["dataset"] != "cement" for x in rows),
                       "ETT matrix incomplete")
            budget.check()
            reports = write_reports(suite, info, rows, docs_dir=suite / "reports")
            budget.check()
            passed = reports["d4"]["passed"]
            atomic_json(suite / "ett-final.json", dict(passed=passed, ett_runs=96,
                d4_passed=sum(row["passed"] for row in reports["d4"]["rows"]), cement_runs=0,
                elapsed_seconds=time.monotonic() - started, suite_sha256=owner["suite_sha256"],
                artifacts=p3.artifacts([suite / "d4.json", suite / "performance.json",
                                        *sorted((suite / "reports").glob("*.md"))])))
            owner["status"] = "ett_passed_pending_independent_review" if passed else "ett_d4_failed"
            p3.require(passed, "D4 failed; original bounds and evidence retained; cement not started")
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
                atomic_json(suite / "executor.json", owner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()
    if args.action == "verify":
        suite, info = p3.context(args.suite)
        print(json.dumps(dict(accepted=len(entries(suite, info)), suite=str(suite))))
        return

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    run(args.suite)


if __name__ == "__main__":
    main()
