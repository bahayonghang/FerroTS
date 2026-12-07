"""Recover the independent cement budget without rewriting frozen controllers.

The coordinator must hold the main suite's executor.lock while calling reopen.
This module owns only the stage budget lock, archives, and cumulative ledger.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import uuid

import p3_budget
from p3_cement_budget import CementBudget
import p3_ett_recovery as ett

PHASE = "cement_and_finalization"
INVALID_LABEL = "final-quality-invalid-device"
require = ett._require


class CementRecoveryBudget(CementBudget, ett.RecoveryBudget):
    """Keep cement disk accounting and the frozen recovery budget's boot samples."""


def _context(stage, release):
    stage = Path(stage).resolve()
    suite = Path(release["suite_path"])
    require(suite.is_absolute() and suite.resolve() == suite
            and stage == suite.with_name(suite.name + "-cement-stage"), "cement recovery stage identity differs")
    release_bytes = (stage / "release.json").read_bytes()
    require(json.loads(release_bytes) == release and release["phase"] == PHASE
            and release["cement_runs"] == 9, "cement release differs from its immutable approval")
    suite_bytes = (suite / "suite.json").read_bytes()
    info = json.loads(suite_bytes)
    require(ett._sha(suite_bytes) == release["evidence"]["suite_sha256"]
            and release["gpu_uuids"] == info["approval"]["gpu_uuids"], "cement parent suite or physical GPU identity differs")
    return stage, suite, info, ett._sha(release_bytes)


def _cause(reason, ledger):
    if reason == ett.ERROR:
        return "sigterm"
    return ett._stop_cause(reason, ledger)


def _invalid_row(row, info):
    return (row["status"] == "finished" and row["returncode"] == 1
            and row.get("label") == INVALID_LABEL and row.get("gpus") == []
            and row.get("gpu_uuids") == []
            and row.get("command") == [info["binary"], "doctor", "--device", "cuda:9"])


def _invalid_payloads(suite, row, info):
    require(_invalid_row(row, info), "unexpected nonzero cement command")
    log = suite / (INVALID_LABEL + ".log")
    require(log.is_file() and not log.is_symlink(), "invalid-device rejection log is unavailable")
    payloads = {"log": log.read_bytes()}
    text = payloads["log"].decode("utf-8")
    require("requested_device: cuda:9" in text and "device initialization" in text,
            "invalid-device log does not prove the requested rejection")
    rejection = suite / (INVALID_LABEL + ".json")
    if rejection.exists():
        require(not rejection.is_symlink(), "invalid-device rejection receipt is a symlink")
        payloads["json"] = rejection.read_bytes()
        value = json.loads(payloads["json"])
        require(value == dict(command=row["command"], exit_code=1, output=text, expected_failure=True),
                "invalid-device rejection receipt differs from its exact command")
    return payloads


def _validate_ledger(ledger, release, info):
    ett._validate_ledger(ledger, {"approval": release})
    for key in ("phase_disk_current_bytes", "phase_disk_peak_bytes"):
        require(type(ledger[key]) in (int, float) and math.isfinite(ledger[key]) and ledger[key] >= 0,
                "invalid cement phase disk counter")
    require(ledger["phase_disk_peak_bytes"] >= ledger["phase_disk_current_bytes"] >= ledger["disk_current_bytes"]
            and ledger["gpu_seconds_used"] <= release["gpu_seconds"]
            and ledger["phase_disk_peak_bytes"] <= release["disk_bytes"], "cement budget counters exceed the approved bounds")
    for row in ledger["commands"]:
        require(row["status"] in ("starting", "running", "finished", "stopped", ett.INTERRUPTED),
                "unknown cement command settlement state")
        if row["status"] == "finished":
            require(row.get("ended_at") and (row["returncode"] == 0 or _invalid_row(row, info)),
                    "unrelated completed command failure prevents cement recovery")
        if row["status"] == "stopped":
            _cause(row["termination_reason"], ledger)
            require(row["returncode"] in (-15, -9) and row.get("ended_at")
                    and type(row.get("pid")) is int and row["pid"] == row.get("pgid")
                    and type(row.get("start_ticks")) is int and row["start_ticks"] > 0
                    and isinstance(row.get("label"), str) and row["label"],
                    "cement command lacks a settled, owned process-group termination")


def _event(ledger, owner, release, covered, *, clock=None, invalid_indexes=()):
    require(owner["phase"] == PHASE and owner["suite_sha256"] == release["evidence"]["suite_sha256"],
            "cement executor does not bind this released suite")
    if owner["status"] == "running" or any(row["status"] in ("starting", "running") for row in ledger["commands"]):
        require(owner.get("boot_id") and ledger.get("supervision_segments") and
                owner["boot_id"] == ledger["supervision_segments"][-1]["clock"]["boot_id"],
                "cement hard reboot lacks durable owner boot evidence")
        # Only the exact, evidence-checked CUDA rejection is a deliberate nonzero command.
        # The frozen ETT helper knows initial-quality only; project that one exit for its time checks.
        view = dict(ledger, commands=[dict(row, returncode=0) if i in invalid_indexes else row
                                     for i, row in enumerate(ledger["commands"])])
        return ett._hard_event(view, dict(owner, phase="ett"), release["evidence"]["suite_sha256"],
                               ett._boot_clock() if clock is None else clock)
    require(ledger["status"] == "stopped" and owner["status"] == "failed" and owner.get("ended_utc"),
            "cement interruption was not settled by its executor")
    kind = _cause(ledger["reason"], ledger)
    reason = ledger["reason"].removeprefix("ETT dispatch stopped: ")
    expected = {ett.ERROR} if kind == "sigterm" else {reason, "RuntimeError: " + reason,
                                                     "RuntimeError: " + ledger["reason"]}
    require(owner.get("error") in expected, "cement executor error differs from its recorded interruption")
    indexes = sorted(ett._stopped_indexes(ledger) - covered)
    require(all(ledger["commands"][i]["status"] == "stopped"
                and ledger["commands"][i]["termination_reason"] == ledger["reason"] for i in indexes),
            "cement stopped command does not belong to this interruption")
    require(not any(row["status"] in ("starting", "running") for row in ledger["commands"]),
            "cement interruption contains unsettled commands")
    return dict(kind=kind, stopped_indexes=indexes)


def _history(stage, release, ledger, info, release_sha, *, allow_new=False):
    _validate_ledger(ledger, release, info)
    history = ledger.get("recovery_history", [])
    require(isinstance(history, list), "invalid cement recovery history")
    covered, invalid = set(), set()
    directories = set()
    previous_count, previous_gpu, previous_peak, previous_phase_peak = 0, 0., 0, 0
    for index, record in enumerate(history):
        relative = Path(record["directory"])
        require(len(relative.parts) == 2 and relative.parts[0] == "recoveries"
                and relative.as_posix() not in directories, "invalid or repeated cement recovery archive")
        directories.add(relative.as_posix())
        archive = stage / relative
        require(archive.resolve() == archive and not archive.is_symlink(), "cement recovery archive is outside the stage")
        require(all(not (archive / name).is_symlink() for name in ("budget.json", "executor.json")),
                "cement recovery snapshot file is a symlink")
        budget_bytes, owner_bytes = (archive / "budget.json").read_bytes(), (archive / "executor.json").read_bytes()
        require(ett._sha(budget_bytes) == record["budget_sha256"]
                and ett._sha(owner_bytes) == record["executor_sha256"]
                and record["release_sha256"] == release_sha
                and record["suite_sha256"] == release["evidence"]["suite_sha256"],
                "cement recovery snapshot hash or release identity differs")
        old, owner = json.loads(budget_bytes), json.loads(owner_bytes)
        _validate_ledger(old, release, info)
        for evidence in record.get("invalid_device_evidence", []):
            command_index = evidence["command_index"]
            require(command_index not in invalid and 0 <= command_index < len(old["commands"])
                    and _invalid_row(old["commands"][command_index], info), "invalid-device archive indexes differ")
            payloads = {}
            for extension, digest in evidence["files"].items():
                require(extension in ("log", "json"), "unknown invalid-device evidence file")
                path = archive / f"invalid-device-{command_index}.{extension}"
                require(not path.is_symlink(), "invalid-device evidence is a symlink")
                payloads[extension] = path.read_bytes()
                require(ett._sha(payloads[extension]) == digest, "archived invalid-device evidence changed")
            text = payloads["log"].decode("utf-8")
            require("requested_device: cuda:9" in text and "device initialization" in text,
                    "archived invalid-device rejection is not proven")
            if "json" in payloads:
                require(json.loads(payloads["json"]) == dict(command=old["commands"][command_index]["command"],
                    exit_code=1, output=text, expected_failure=True), "archived invalid-device receipt differs")
            invalid.add(command_index)
        require({i for i, row in enumerate(old["commands"]) if _invalid_row(row, info)} <= invalid,
                "cement recovery lacks its invalid-device rejection evidence")
        event = _event(old, owner, release, covered, clock=record.get("recovery_clock"), invalid_indexes=invalid)
        require(all(record.get(key) == value for key, value in event.items())
                and (event["kind"] == "hard_reboot" or not record.get("unobserved_gpu_seconds")),
                "cement recovery event or conservative debit changed")
        expected = ett._apply_hard_event(old["commands"], record) if event["kind"] == "hard_reboot" else old["commands"]
        count = len(old["commands"])
        require(record["command_count"] == count and count >= previous_count
                and ledger["commands"][:count] == expected, "cement command history or process provenance changed")
        require(old.get("recovery_history", []) == history[:index]
                and all(old[key] == ledger[key] for key in ett.IDENTITY_FIELDS),
                "cement recovery chain or original budget baselines changed")
        after = old["gpu_seconds_used"] + event.get("unobserved_gpu_seconds", 0.)
        require(previous_gpu <= old["gpu_seconds_used"] and after <= ledger["gpu_seconds_used"]
                and previous_peak <= old["disk_peak_bytes"] <= ledger["disk_peak_bytes"]
                and previous_phase_peak <= old["phase_disk_peak_bytes"] <= ledger["phase_disk_peak_bytes"],
                "cement cumulative elapsed or disk peak was reset")
        covered |= set(event["stopped_indexes"])
        previous_count, previous_gpu = count, after
        previous_peak, previous_phase_peak = old["disk_peak_bytes"], old["phase_disk_peak_bytes"]
    require(covered <= ett._stopped_indexes(ledger), "historical cement interruption was rewritten")
    if not allow_new:
        require(covered == ett._stopped_indexes(ledger), "cement stopped command lacks immutable recovery evidence")
    return covered, invalid


def validate_history(stage, release, ledger):
    """Return interruption indexes proven by immutable stage-local snapshots."""
    stage, suite, info, release_sha = _context(stage, release)
    covered, invalid = _history(stage, release, ledger, info, release_sha)
    for index, row in enumerate(ledger["commands"]):
        if _invalid_row(row, info) and index not in invalid:
            _invalid_payloads(suite, row, info)
    return covered


def _idle(ledger, owner, indexes, old_boot_id):
    owner = dict(owner)
    if "process_start_ticks" not in owner:
        process = p3_budget._proc(owner["pid"])
        require(not process or process["state"] == "Z", "legacy cement executor PID is still live")
        owner["process_start_ticks"] = "0"
    ett._idle(ledger, owner, indexes, old_boot_id)


def reopen(stage, release):
    """Call under the main suite executor lock; never change the ETT budget or release."""
    stage, suite, info, release_sha = _context(stage, release)
    require(not (stage / "cement-final.json").exists(), "cement stage already has a terminal result")
    with (stage / "budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget_bytes, owner_bytes = (stage / "budget.json").read_bytes(), (stage / "executor.json").read_bytes()
        ledger, owner = json.loads(budget_bytes), json.loads(owner_bytes)
        covered, invalid = _history(stage, release, ledger, info, release_sha, allow_new=True)
        new_invalid = {index: _invalid_payloads(suite, row, info) for index, row in enumerate(ledger["commands"])
                       if _invalid_row(row, info) and index not in invalid}
        require(len(new_invalid) <= 1, "multiple unarchived invalid-device commands cannot share one proof file")
        event = _event(ledger, owner, release, covered, invalid_indexes=invalid | new_invalid.keys())
        require(release["gpu_seconds"] - ledger["gpu_seconds_used"] - event.get("unobserved_gpu_seconds", 0.) >
                p3_budget.GPU_STOP_RESERVE_SECONDS and ledger["phase_disk_peak_bytes"] < release["disk_stop_bytes"],
                "cement phase has no remaining approved time or disk allowance")
        require(shutil.disk_usage(stage).free >= p3_budget.FREE_FLOOR_BYTES, "filesystem has less than 5 GiB free")
        old_boot = ledger["supervision_segments"][-1]["clock"]["boot_id"] if event["kind"] == "hard_reboot" else None
        _idle(ledger, owner, event["stopped_indexes"], old_boot)
        directory = "recoveries/" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex
        archive = stage / directory
        archive.mkdir(parents=True, exist_ok=False)
        ett._write_snapshot(archive / "budget.json", budget_bytes)
        ett._write_snapshot(archive / "executor.json", owner_bytes)
        evidence = []
        for index, payloads in sorted(new_invalid.items()):
            for extension, payload in payloads.items():
                ett._write_snapshot(archive / f"invalid-device-{index}.{extension}", payload)
            evidence.append(dict(command_index=index, files={extension: ett._sha(payload)
                                                             for extension, payload in payloads.items()}))
        ett._sync_directory(archive)
        ett._sync_directory(archive.parent)
        record = dict(format_version=1, directory=directory, release_sha256=release_sha,
            suite_sha256=release["evidence"]["suite_sha256"], budget_sha256=ett._sha(budget_bytes),
            executor_sha256=ett._sha(owner_bytes), command_count=len(ledger["commands"]),
            recorded_at=dt.datetime.now(dt.timezone.utc).isoformat(), invalid_device_evidence=evidence, **event)
        if event["kind"] == "hard_reboot":
            ledger["commands"] = ett._apply_hard_event(ledger["commands"], record)
            ledger["gpu_seconds_used"] += event["unobserved_gpu_seconds"]
        ledger.update(status="ready", reason=None, updated_at=record["recorded_at"],
                      recovery_history=[*ledger.get("recovery_history", []), record])
        validate_history(stage, release, ledger)
        _idle(ledger, owner, event["stopped_indexes"], old_boot)
        require((stage / "budget.json").read_bytes() == budget_bytes
                and (stage / "executor.json").read_bytes() == owner_bytes
                and ett._sha((stage / "release.json").read_bytes()) == release_sha,
                "cement recovery inputs changed under lock")
        pending = stage / ("budget-recovery-" + uuid.uuid4().hex + ".pending")
        with pending.open("x") as handle:
            json.dump(ledger, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, stage / "budget.json")
        ett._sync_directory(stage)
        return record
