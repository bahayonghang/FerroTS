"""Continue the released P3 cement matrix using its original approval and budget."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import fcntl
import os
from pathlib import Path
import queue
import signal
import threading
import uuid

import p3_acceptance as p3
import p3_budget
import p3_cement_acceptance as original
import p3_cement_recovery as recovery
import p3_cement_resume as rust
import p3_ett_continue as ett
from p3_reports import write_reports


def extension(stage, *, create=False):
    path = stage / "continuation-tools.json"
    inputs = [Path(__file__), Path(recovery.__file__), Path(rust.__file__),
              Path(__file__).with_suffix(".sh")]
    expected = dict(release_sha256=p3.sha256(stage / "release.json"),
                    inputs=p3.artifacts(inputs))
    if create and not path.exists():
        ett.atomic_json(path, expected)
    p3.require(p3.read_json(path) == expected, "cement continuation tool or release identity differs")
    return expected


def run_matrix(suite, info, stage, budget):
    """Resume pinned cells first, then dispatch the untouched cells to either idle card."""
    shared = queue.Queue()
    pinned = {device: [] for device in info["devices"]}
    stopped = threading.Event()
    for cell in p3.matrix(cement=True):
        destination = suite / "entries" / (p3.key_for(*cell) + ".json")
        if destination.exists():
            rust.verify_entry(p3.read_json(destination), suite, info, stage)
            continue
        checkpoint = rust.candidate(suite, info, cell)
        job = (cell, checkpoint, destination)
        if checkpoint is None:
            shared.put(job)
        else:
            pinned[checkpoint["device"]].append(job)

    def publish(job, device):
        cell, checkpoint, destination = job
        try:
            budget.check()
            entry = rust.run_cell(suite, info, cell, device, budget, checkpoint)
            rust.verify_entry(entry, suite, info, stage)
            ett.atomic_json(destination, entry)
            print(f"ACCEPTED {p3.key_for(*cell)} {device}", flush=True)
        except BaseException as error:
            stopped.set()
            budget.cancel(f"{type(error).__name__}: {error}")
            raise

    def worker(device):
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

    with ThreadPoolExecutor(max_workers=len(pinned)) as pool:
        futures = [pool.submit(worker, device) for device in pinned]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException as error:
            stopped.set()
            budget.cancel(f"{type(error).__name__}: {error}")
            raise


def preserve_uncommitted_quality(suite, stage):
    if (suite / "final-quality.json").exists():
        return
    diagnostics = [suite / f"final-quality-invalid-device.{suffix}" for suffix in ("log", "json")]
    diagnostics = [path for path in diagnostics if path.exists()]
    if diagnostics:
        archive = stage / "interrupted-final-quality" / uuid.uuid4().hex
        archive.mkdir(parents=True, exist_ok=False)
        for path in diagnostics:
            path.rename(archive / path.name)


def finish(suite, info, stage, release, budget, continuation):
    rows = []
    for path in sorted((suite / "entries").glob("*.json")):
        row = p3.read_json(path)
        if path.name.startswith("rust-cement-"):
            rust.verify_entry(row, suite, info, stage)
        else:
            ett.verify_entry(row, suite, info)
        rows.append(row)
    p3.require(len(rows) == 105, "the combined ETT and cement matrix is incomplete")
    recomputed = p3.recompute(suite, info, rows, budget)
    preserve_uncommitted_quality(suite, stage)
    quality = p3.quality(suite, info, "final-quality", budget)
    entry_hashes = original.cement_entry_hashes(suite, rows, budget, recomputed["receipts"] + quality["receipts"])
    reports = write_reports(stage, info, rows, docs_dir=stage / "reports")
    p3.require(reports["passed"] and len(reports["cement"]["rows"]) == 108,
               "combined report or cement coverage is incomplete")
    p3.context(suite)
    p3.verify_artifacts(release["controller_inputs"])
    p3.verify_artifacts(continuation["inputs"])
    p3.checked_gate(suite, info, "ett-final")
    budget.check()
    recovery.validate_history(stage, release, budget.state)
    outputs = [suite / "recompute.json", suite / "final-quality.json",
               *(stage / name for name in ("d4.json", "cement.json", "performance.json")),
               *sorted((stage / "reports").glob("*.md"))]
    ett.atomic_json(stage / "cement-final.json", dict(passed=True, independent_final_review_pending=True,
        suite_path=str(suite), suite_sha256=release["evidence"]["suite_sha256"],
        reports_path=str(stage / "reports"), ett_runs=96, d4_passed=32, cement_runs=9,
        cement_metrics=len(reports["cement"]["rows"]), recompute=recomputed["result"], quality=quality["counts"],
        cement_entry_sha256=entry_hashes, release_sha256=p3.sha256(stage / "release.json"),
        continuation_tools_sha256=p3.sha256(stage / "continuation-tools.json"),
        budget_sha256=p3.sha256(stage / "budget.json"), artifacts=p3.artifacts(outputs)))


def run(suite):
    suite, info = p3.context(suite)
    stage = suite.with_name(suite.name + "-cement-stage")
    with (suite / "executor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p3.require(not (stage / "cement-final.json").exists(), "cement phase already finalized")
        existing = p3.read_json(stage / "release.json")
        evidence = original.ett_evidence(suite, info)
        target = Path(os.environ["CARGO_TARGET_DIR"]).resolve()
        p3.require(str(target) == p3.read_json(suite / "budget.json")["target_dir"],
                   "CUDA build target differs from ETT")
        p3.require_environment()
        p3.require(p3.gpu_inventory(info["approval"]) == info["environment"]["physical_gpus"],
                   "frozen physical GPU environment differs")
        for name, digest in info["data"].items():
            p3.require(p3.sha256(p3.ROOT / name) == digest, f"frozen dataset fingerprint changed: {name}")
        release, _ = original.bind_release(stage, suite, info, Path(existing["conditional_approval_path"]),
                                           Path(existing["review_path"]), evidence)
        if (stage / "continuation-tools.json").exists():
            extension(stage)
        ledger = p3.read_json(stage / "budget.json")
        previous = p3.read_json(stage / "executor.json")
        if ledger["status"] != "ready" or previous["status"] == "running":
            recovery.reopen(stage, release)
            ledger = p3.read_json(stage / "budget.json")
        recovery.validate_history(stage, release, ledger)
        continuation = extension(stage, create=True)
        process = p3_budget._proc(os.getpid())
        owner = dict(phase="cement_and_finalization", status="running", pid=os.getpid(),
                     process_start_ticks=process["start_ticks"], boot_id=ett.BOOT_ID.read_text().strip(),
                     started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), suite_sha256=evidence["suite_sha256"])
        budget = None
        try:
            ett.atomic_json(stage / "executor.json", owner)
            budget = recovery.CementRecoveryBudget(stage, release, target, quality_root=p3.ROOT)
            run_matrix(suite, info, stage, budget)
            finish(suite, info, stage, release, budget, continuation)
            owner["status"] = "passed_pending_independent_final_review"
        except BaseException as error:
            owner.update(status="failed", error=f"{type(error).__name__}: {error}")
            if budget is not None:
                budget.cancel(owner["error"])
            raise
        finally:
            try:
                if budget is not None:
                    budget.close()
            finally:
                owner["ended_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                ett.atomic_json(stage / "executor.json", owner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    run(args.suite)


if __name__ == "__main__":
    main()
