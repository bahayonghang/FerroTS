"""Resume the frozen WaveForM ETT controller after a settled foreign-GPU stop."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re

import p3_budget
import waveform_ett as ett


def snapshot(path, payload):
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def verify_stop(ledger, approval, devices):
    reason = ledger.get("reason") or ""
    foreign = re.fullmatch(r"RuntimeError: foreign or unassigned GPU compute process: (GPU-[a-f0-9-]+) pid=(\d+)", reason)
    ett.require(ledger["status"] == "stopped" and foreign is not None and foreign[1] in approval["gpu_uuids"],
                "the ledger does not describe a settled foreign-GPU interruption")
    ett.require(ledger["approval"] == approval and list(devices) == approval["gpu_uuids"]
                and not any(devices.values()), "approved physical GPUs or their current ownership differ")
    rows = ledger["commands"]
    used = ledger["gpu_seconds_used"]
    measured = sum(row["elapsed_s"] * len(row["gpus"]) for row in rows)
    ett.require(all(row["status"] in ("finished", "stopped") and row["returncode"] is not None for row in rows)
                and math.isfinite(used) and math.isclose(used, measured, abs_tol=0.01), "cumulative accounting is unsettled")
    ett.require(approval["gpu_seconds"] - used > len(devices) * p3_budget.GPU_STOP_RESERVE_SECONDS
                and ledger["disk_peak_bytes"] < approval["disk_stop_bytes"], "original budget is exhausted")
    stopped = [row for row in rows if row["status"] == "stopped" and row["termination_reason"] == reason]
    covered = {(row["pgid"], row["start_ticks"], row["started_at"])
               for item in ledger.get("recovery_history", []) for row in item["stopped"]}
    pending = [row for row in stopped if (row["pgid"], row["start_ticks"], row["started_at"]) not in covered]
    ett.require(pending and all(row["returncode"] in (-15, -9) and row["pgid"] != int(foreign[2]) for row in pending),
                "no new safely stopped process groups to recover")
    return pending


def recover(suite):
    info = ett.load(suite)
    ledger_path = suite / "budget.json"
    initial_owner = suite / "controller-start.json"
    with (suite / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        payload = ledger_path.read_bytes()
        ledger = json.loads(payload)
        pending = verify_stop(ledger, info["approval"], p3_budget._gpu_snapshot())
        ett.require(all(not p3_budget._members(row["pgid"]) for row in pending),
                    "a stopped process group still owns a live process")
        owner = json.loads(initial_owner.read_text())
        process = p3_budget._proc(owner["pid"])
        if process and process["state"] != "Z":
            command = Path(f"/proc/{owner['pid']}/cmdline").read_bytes().split(b"\0")
            ett.require(os.fsencode(str(suite)) not in command, "the original suite controller is still running")
        now = dt.datetime.now(dt.timezone.utc)
        archive = suite / "recoveries" / now.strftime("%Y%m%dT%H%M%S%fZ")
        archive.mkdir(parents=True, exist_ok=False)
        snapshot(archive / "budget-before.json", payload)
        snapshot(archive / "initial-controller.json", initial_owner.read_bytes())
        record = dict(format_version=1, suite_sha256=ett.sha256(suite / "suite.json"),
                      old_budget_sha256=hashlib.sha256(payload).hexdigest(), archived_budget=str(archive / "budget-before.json"),
                      recovered_at=now.isoformat(), reason=ledger["reason"], stopped=pending,
                      accepted_entries=len(list((suite / "entries").glob("*.json"))),
                      gpu_seconds_used=ledger["gpu_seconds_used"], disk_peak_bytes=ledger["disk_peak_bytes"],
                      pid=os.getpid(), boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                      policy="keep checkpoints and attempts; rerun only unpublished cells with the frozen executor")
        ett.save(archive / "recovery.json", record)
        verify_stop(ledger, info["approval"], p3_budget._gpu_snapshot())
        ledger.update(status="ready", reason=None, updated_at=now.isoformat(),
                      recovery_history=[*ledger.get("recovery_history", []), record])
        ett.save(ledger_path, ledger)
    print(f"RECOVERED {archive}; continuing from {record['accepted_entries']}/96", flush=True)
    ett.run(suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    suite = parser.parse_args().suite.resolve()
    ett.require(suite.parent == (ett.ROOT / "runs/waveform-acceptance").resolve(), "not a WaveForM acceptance suite")
    ett.install_signal_handlers()
    recover(suite)


if __name__ == "__main__":
    main()
