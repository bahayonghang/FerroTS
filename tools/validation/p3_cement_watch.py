"""Run the frozen cement controller with bounded retries after external GPU stops."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import p3_acceptance as p3
import p3_budget as budget
import p3_cement_continue as controller
import p3_cement_recovery as recovery
import p3_cement_resume as rust
from p3_ett_continue import atomic_json

IDLE_SECONDS = 60
POLL_SECONDS = 5
IDLE_WAIT_LIMIT_SECONDS = 6 * 3600
MAX_RETRIES = 3
MAX_STALLED_STOPS = 2
BARE_FOREIGN_PREFIX = "foreign or unassigned GPU compute process: "


def wait_for_idle(expected_uuids, report):
    deadline = time.monotonic() + IDLE_WAIT_LIMIT_SECONDS
    idle_since = None
    last_busy = None
    while time.monotonic() < deadline:
        observed = budget._gpu_snapshot()
        p3.require(list(observed) == expected_uuids, "approved physical GPU identity changed")
        now = time.monotonic()
        busy = {uuid: pids for uuid, pids in observed.items() if pids}
        if busy != last_busy:
            report(busy)
            last_busy = busy
        if busy:
            idle_since = None
        elif idle_since is None:
            idle_since = now
        elif now - idle_since >= IDLE_SECONDS:
            return
        time.sleep(min(POLL_SECONDS, max(0, deadline - now)))
    raise TimeoutError("approved GPUs did not have a continuous idle window")


def progress(suite, info):
    committed = 0
    accepted = 0
    for cell in p3.matrix(cement=True):
        entry = suite / "entries" / (p3.key_for(*cell) + ".json")
        if entry.is_file():
            accepted += 1
            committed += p3.read_json(entry)["summary"]["optimizer_steps"]
        else:
            checkpoint = rust.candidate(suite, info, cell)
            if checkpoint:
                committed += checkpoint["state"]["global_optimizer_step"]
    gates = sum((suite / name).is_file() for name in ("recompute.json", "final-quality.json"))
    return (accepted, gates, committed)


def foreign_stop_view(stage, release, ledger, owner):
    """Validate a settled external GPU stop, including a pre-dispatch check."""
    reason = ledger["reason"] or ""
    bare = reason.startswith(BARE_FOREIGN_PREFIX)
    checked = dict(ledger, reason="RuntimeError: " + reason) if bare else ledger
    if recovery._cause(checked["reason"], checked) != "foreign_gpu":
        raise RuntimeError("stop is not an external GPU conflict")
    _, _, info, release_sha = recovery._context(stage, release)
    covered, invalid = recovery._history(stage, release, checked, info, release_sha, allow_new=True)
    event = recovery._event(checked, owner, release, covered, invalid_indexes=invalid)
    if event["kind"] != "foreign_gpu" or (
            bare and (event["stopped_indexes"] or owner["error"] != checked["reason"])):
        raise RuntimeError("unprefixed stop does not prove an interruption before command dispatch")
    return checked


def normalize_startup_stop(suite, stage, release, archive):
    """Retain the raw ledger and add its missing type prefix for the frozen reader."""
    ledger_path = stage / "budget.json"
    if not (p3.read_json(ledger_path)["reason"] or "").startswith(BARE_FOREIGN_PREFIX):
        return
    with (suite / "executor.lock").open("a") as executor, (stage / "budget.lock").open("a") as budget_lock:
        fcntl.flock(executor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(budget_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = ledger_path.read_bytes()
        ledger = json.loads(raw)
        if not (ledger["reason"] or "").startswith(BARE_FOREIGN_PREFIX):
            return
        owner_bytes = (stage / "executor.json").read_bytes()
        owner = json.loads(owner_bytes)
        checked = foreign_stop_view(stage, release, ledger, owner)
        archive.mkdir()
        recovery.ett._write_snapshot(archive / "budget.json", raw)
        recovery.ett._write_snapshot(archive / "executor.json", owner_bytes)
        atomic_json(archive / "normalization.json", dict(recorded_utc=budget._utc(),
            ledger_sha256=recovery.ett._sha(raw), executor_sha256=recovery.ett._sha(owner_bytes),
            original_reason=ledger["reason"], normalized_reason=checked["reason"]))
        recovery.ett._sync_directory(archive.parent)
        atomic_json(ledger_path, checked)


def stopped_by_foreign(stage, release, previous_owner):
    ledger = p3.read_json(stage / "budget.json")
    owner = p3.read_json(stage / "executor.json")
    if owner == previous_owner or ledger["status"] != "stopped" or owner["status"] != "failed":
        return False
    try:
        foreign_stop_view(stage, release, ledger, owner)
        return True
    except RuntimeError:
        return False


def run_controller(suite, log):
    command = ["bash", str(p3.ROOT / "tools/validation/p3_cement_continue.sh"), str(suite)]
    with log.open("xb") as output:
        process = subprocess.Popen(command, cwd=p3.ROOT, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait()
        except BaseException:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                process.wait(timeout=45)
            raise


def supervise(suite, info, stage, release, output):
    def record(status, attempt, **details):
        atomic_json(output / "status.json", dict(status=status, attempt=attempt, pid=os.getpid(),
                    recorded_utc=budget._utc(), **details))

    stalls = 0
    for attempt in range(1, MAX_RETRIES + 2):
        if (stage / "cement-final.json").is_file():
            record("final_receipt_present", attempt)
            return 0
        normalize_startup_stop(suite, stage, release, output / f"attempt-{attempt:02d}-startup-stop")
        before = progress(suite, info)
        record("waiting_gpu_idle", attempt, progress=before, busy={})
        wait_for_idle(release["gpu_uuids"],
                      lambda busy: record("waiting_gpu_idle", attempt, progress=before, busy=busy))
        owner = p3.read_json(stage / "executor.json")
        log = output / f"attempt-{attempt:02d}.log"
        record("running_controller", attempt, progress=before, log=log.name)
        code = run_controller(suite, log)
        if (stage / "cement-final.json").is_file():
            record("final_receipt_present", attempt, exit_code=code, log=log.name)
            return code
        if not stopped_by_foreign(stage, release, owner):
            record("stopped", attempt, exit_code=code, log=log.name,
                   reason="controller exit lacks a new, verified external GPU stop")
            return code or 1
        after = progress(suite, info)
        stalls = 0 if after > before else stalls + 1
        ledger = p3.read_json(stage / "budget.json")
        reason = ledger["reason"]
        retry = attempt <= MAX_RETRIES and stalls < MAX_STALLED_STOPS
        atomic_json(output / f"attempt-{attempt:02d}-stop.json", dict(reason=reason, retry=retry,
                    before=before, after=after, ledger_sha256=p3.sha256(stage / "budget.json")))
        if not retry:
            record("stopped", attempt, exit_code=code, log=log.name, progress=after,
                   reason="automatic retry limit reached" if attempt > MAX_RETRIES
                   else "two consecutive external stops without committed progress")
            return code or 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    suite, info = p3.context(args.suite)
    stage = suite.with_name(suite.name + "-cement-stage")
    output = args.output.resolve()
    development = p3.ROOT / "runs/p3-development"
    p3.require(output.is_relative_to(development) and output != development,
               "watcher output must be in ignored P3 development evidence")
    os.umask(0o077)

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    with (stage / "cement-watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller.extension(stage)
        release = p3.read_json(stage / "release.json")
        recovery._context(stage, release)
        output.mkdir(parents=True, exist_ok=False)
        try:
            return supervise(suite, info, stage, release, output)
        except BaseException as error:
            atomic_json(output / "error.json", dict(recorded_utc=budget._utc(), error=f"{type(error).__name__}: {error}"))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
