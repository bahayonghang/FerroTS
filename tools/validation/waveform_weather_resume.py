"""Resume a settled Weather24 GPU-ownership interruption under its frozen budget."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path

import p3_budget
from waveform_ett_recover import snapshot, verify_stop
import waveform_weather_paired as weather


def pending_commands(ledger, approval, devices):
    # The pre-frozen recovery records an empty ledger and has no stopped commands.
    history = [record for record in ledger.get("recovery_history", []) if "stopped" in record]
    return verify_stop(dict(ledger, recovery_history=history), approval, devices)


def resume(suite):
    info = weather.load(suite)
    ledger_path = suite / "budget.json"
    with (suite / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        payload = ledger_path.read_bytes()
        ledger = json.loads(payload)
        pending = pending_commands(ledger, info["approval"], p3_budget._gpu_snapshot())
        weather.require(all(not p3_budget._members(row["pgid"]) for row in pending), "a stopped Weather group is still live")
        owners = sorted(suite.glob("controller*start.json"))
        for owner in owners:
            pid = weather.read_json(owner)["pid"]
            if pid == os.getpid():
                continue
            process = p3_budget._proc(pid)
            if process and process["state"] != "Z":
                command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                weather.require(os.fsencode(str(suite)) not in command, "another Weather controller is still live")
        now = dt.datetime.now(dt.timezone.utc)
        archive = suite / "recoveries" / now.strftime("%Y%m%dT%H%M%S%fZ")
        archive.mkdir(parents=True, exist_ok=False)
        before = archive / "budget-before.json"
        snapshot(before, payload)
        for owner in owners:
            snapshot(archive / owner.name, owner.read_bytes())
        record = dict(format_version=1, suite_sha256=weather.sha256(suite / "suite.json"),
                      archived_budget=str(before), before_sha256=weather.sha256(before), recovered_at=now.isoformat(),
                      reason=ledger["reason"], stopped=pending, gpu_seconds_used=ledger["gpu_seconds_used"],
                      disk_peak_bytes=ledger["disk_peak_bytes"], pid=os.getpid(),
                      accepted_entries=len(list((suite / "entries").glob("*.json"))))
        weather.save(archive / "recovery.json", record)
        pending_commands(ledger, info["approval"], p3_budget._gpu_snapshot())
        ledger.update(status="ready", reason=None, updated_at=now.isoformat(),
                      recovery_history=[*ledger.get("recovery_history", []), record])
        weather.save(ledger_path, ledger)
    print(f"RECOVERED Weather24 from {record['accepted_entries']}/24; evidence {archive}", flush=True)
    weather.run(suite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    suite = parser.parse_args().suite.resolve()
    weather.require(suite.parent == weather.ETT_SUITE.parent and suite.name.endswith("weather-paired-rng-v1"),
                    "use a frozen Weather24 suite")
    weather.native.install_signal_handlers()
    resume(suite)
