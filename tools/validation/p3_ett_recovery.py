"""Recover bounded external interruptions without resetting the approved ETT suite."""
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
import signal
import time
import tomllib
import uuid

import p3_acceptance as p3
import p3_budget

ERROR = "KeyboardInterrupt: received signal 15"
REASON = "ETT dispatch stopped: " + ERROR
IDENTITY_FIELDS = ("format_version", "approval", "approval_sha256", "target_dir",
                   "target_baseline", "quality_root", "quality_baseline", "created_at")
INTERRUPTED = "interrupted_unobserved"
CLOCK_GUARD_SECONDS = 2.
NATIVE_REJECTION = "native_resume_environment_rejection"
NATIVE_STDERR = b"resume failed: invalid training state: resume source/environment/device mismatch\n"


def _boot_clock():
    wall = time.time()
    uptime = time.clock_gettime(time.CLOCK_BOOTTIME)
    started = next(float(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                   if line.startswith("btime "))
    return dict(boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                wall_unix=wall, boottime_s=uptime, boot_started_unix=started)


def _validate_clock(clock):
    _require(isinstance(clock.get("boot_id"), str) and str(uuid.UUID(clock["boot_id"])) == clock["boot_id"],
             "invalid durable boot identity")
    _require(all(type(clock[key]) in (int, float) and math.isfinite(clock[key]) and clock[key] >= 0
                 for key in ("wall_unix", "boottime_s", "boot_started_unix"))
             and abs(clock["wall_unix"] - clock["boottime_s"] - clock["boot_started_unix"]) <= CLOCK_GUARD_SECONDS,
             "boot and wall clock evidence is inconsistent")


class RecoveryBudget(p3_budget.Budget):
    """Add durable boot samples to the unchanged budget implementation's saves."""
    def _save(self):
        # A rejected constructor must not overwrite evidence from the old boot.
        if self.state["status"] != "stopped" or self._active:
            clock = _boot_clock()
            _validate_clock(clock)
            owner = p3_budget._proc(os.getpid())
            sample = dict(clock=clock, owner_pid=os.getpid(), owner_start_ticks=owner["start_ticks"],
                command_count=len(self.state["commands"]), gpu_seconds_used=self.state["gpu_seconds_used"],
                active_indexes=[i for i, row in enumerate(self.state["commands"])
                                if row["status"] in ("starting", "running")])
            segments = self.state.setdefault("supervision_segments", [])
            if not segments or segments[-1]["clock"]["boot_id"] != clock["boot_id"]:
                segments.append(sample)
            else:
                segments[-1] = sample
        super()._save()


def _require(value, message):
    if not value:
        raise RuntimeError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _approval_digest(approval):
    return _sha(json.dumps(approval, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode())


def _validate_ledger(ledger, info):
    _require(ledger["approval"] == info["approval"] and ledger["approval_sha256"] ==
             _approval_digest(info["approval"]), "recovery approval differs from the frozen suite")
    _require(not ledger.get("termination_errors"), "termination errors prevent ETT recovery")
    for key in ("gpu_seconds_used", "disk_current_bytes", "disk_peak_bytes"):
        value = ledger[key]
        _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                 "invalid cumulative budget counter: " + key)
    _require(ledger["disk_peak_bytes"] >= ledger["disk_current_bytes"], "disk peak counter decreased")
    charged = 0.
    for row in ledger["commands"]:
        _require(type(row["elapsed_s"]) in (int, float) and math.isfinite(row["elapsed_s"])
                 and row["elapsed_s"] >= 0, "invalid command elapsed time")
        gpus = row["gpus"]
        _require(len(gpus) == len(set(gpus)) and all(type(gpu) is int and
                 0 <= gpu < len(info["approval"]["gpu_uuids"]) for gpu in gpus),
                 "invalid command physical GPU assignment")
        _require(row["gpu_uuids"] == [info["approval"]["gpu_uuids"][gpu] for gpu in gpus],
                 "command physical GPU identity differs")
        charged += row["elapsed_s"] * len(gpus)
    for record in ledger.get("recovery_history", []):
        debit = record.get("unobserved_gpu_seconds", 0.)
        _require(type(debit) in (int, float) and math.isfinite(debit) and debit >= 0,
                 "invalid unobserved GPU debit")
        charged += debit
    _require(math.isclose(charged, ledger["gpu_seconds_used"], rel_tol=1e-9, abs_tol=1e-5),
             "cumulative GPU counter differs from the preserved command durations")


def _stopped_indexes(ledger):
    return {index for index, row in enumerate(ledger["commands"])
            if row["status"] in ("stopped", INTERRUPTED)}


def _stop_cause(reason, ledger):
    if reason == REASON:
        return "sigterm"
    match = re.fullmatch(r"(?:ETT dispatch stopped: )?RuntimeError: foreign or unassigned GPU compute process: (GPU-[^\s]+) pid=([1-9][0-9]*)", reason or "")
    _require(match and match[1] in ledger["approval"]["gpu_uuids"],
             "only a settled SIGTERM or recorded foreign GPU stop can be recovered")
    culprit = int(match[2])
    _require(not any(row.get("termination_reason") == reason and
                 (culprit in (row.get("pid"), row.get("pgid")) or any(
                     observed.get("pid") == culprit for observed in row.get("observed_compute_by_gpu", {}).values()))
                 for row in ledger["commands"]), "unassigned own GPU process is not an external interruption")
    return "foreign_gpu"


def _native_permissions(ledger):
    events = [record for record in ledger.get("recovery_history", []) if record.get("kind") == NATIVE_REJECTION]
    return ({index for record in events for index in record["failed_indexes"]},
            {record["cancellation_reason"] for record in events})


def _finished_failures(ledger):
    return {index for index, row in enumerate(ledger["commands"])
            if row["status"] == "finished" and row["returncode"] != 0 and not (
                row.get("label") == "initial-quality-invalid-device" and row["returncode"] == 1
                and row["command"][-3:] == ["doctor", "--device", "cuda:9"])}


def _validate_abort(ledger, owner, suite_sha, *, native=None):
    _require(ledger["status"] == "stopped", "only a stopped ETT ledger can be recovered")
    failures, cancellation_reasons = _native_permissions(ledger)
    if native is not None:
        _require(ledger["reason"] == native["cancellation_reason"], "native resume cancellation reason differs")
        expected_errors = {native["executor_error"]}
        failures.update(native["failed_indexes"])
        cancellation_reasons.add(native["cancellation_reason"])
    else:
        cause = _stop_cause(ledger["reason"], ledger)
        reason = ledger["reason"].removeprefix("ETT dispatch stopped: ")
        expected_errors = {ERROR} if cause == "sigterm" else {reason, "RuntimeError: " + reason,
                                                             "RuntimeError: " + ledger["reason"]}
    _require(owner["status"] == "failed" and owner["phase"] == "ett"
             and owner["error"] in expected_errors and owner["suite_sha256"] == suite_sha
             and owner.get("ended_utc"), "executor does not bind completed interruption cleanup")
    _require(not ledger.get("termination_errors"), "termination cleanup was incomplete")
    stopped = _stopped_indexes(ledger)
    _require(stopped, "recovery requires at least one intentionally stopped command")
    for index, row in enumerate(ledger["commands"]):
        if row["status"] == INTERRUPTED:
            continue  # Its exact transformation is validated by its earlier recovery record.
        _require(row["status"] in ("finished", "stopped") and row.get("ended_at"),
                 "unsettled command prevents ETT recovery")
        if index in stopped:
            if row["termination_reason"] not in cancellation_reasons:
                _stop_cause(row["termination_reason"], ledger)
            _require(row["returncode"] in (-15, -9)
                     and type(row.get("pid")) is int and row["pid"] == row.get("pgid")
                     and type(row.get("start_ticks")) is int and row["start_ticks"] > 0
                     and isinstance(row.get("label"), str) and row["label"],
                     "stopped command lacks a bound, intentional termination")
        else:
            expected_rejection = (row.get("label") == "initial-quality-invalid-device"
                and row["returncode"] == 1 and row["command"][-3:] == ["doctor", "--device", "cuda:9"])
            _require(row["returncode"] == 0 or expected_rejection or (index in failures and row["returncode"] == 1),
                     "an unrelated command failure prevents SIGTERM recovery")
    return stopped


def _native_resume_event(suite, ledger, owner, info, covered):
    """Admit only the frozen CLI's verified pre-session environment rejection."""
    match = re.fullmatch(r"(rust-(?:ETTh[12]|ETTm[12])-h(?:96|192|336|720)-s(?:2021|2022|2023)): (ValueError: command failed; original evidence retained in (.+))",
                         ledger.get("reason") or "")
    _require(match, "stop is not a native resume pre-training rejection")
    key, error, location = match.groups()
    directory = Path(location)
    _require(directory.is_absolute() and directory.resolve() == directory
             and directory.parent == suite / "commands" / (key + "-resume"),
             "native resume failed receipt is outside its exact command directory")
    receipt_path = directory / "receipt.json"
    _require(not receipt_path.is_symlink(), "native resume failed receipt is a symlink")
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    rows = [(index, row) for index, row in enumerate(ledger["commands"])
            if row.get("label") == key + "-resume" and row.get("status") == "finished"
            and row.get("returncode") == 1 and row == receipt.get("budget")]
    _require(len(rows) == 1, "native resume failed receipt does not bind one exact ledger command")
    index, row = rows[0]
    prior_failures, _ = _native_permissions(ledger)
    _require(index not in prior_failures and type(row.get("pid")) is int and
             row["pid"] == row.get("pgid") and type(row.get("start_ticks")) is int
             and row["start_ticks"] > 0 and row.get("ended_at") and row.get("termination_reason") is None,
             "native resume failure lacks a new settled process identity")
    command = row["command"]
    _require(len(command) == 4 and command[:3] == [info["binary"], "resume", "--checkpoint"]
             and receipt["command"] == command and receipt["key"] == row["label"]
             and receipt["directory"] == str(directory) and receipt["exit_code"] == 1
             and receipt["suite_sha256"] == _sha((suite / "suite.json").read_bytes())
             and receipt["source_sha256"] == info["source"]["source_sha256"],
             "native resume rejection receipt identity or command differs")
    for path, expected in receipt["files"].items():
        artifact = Path(path)
        _require(artifact.resolve() == artifact and artifact.is_relative_to(directory)
                 and artifact.is_file() and artifact.stat().st_size == expected["bytes"]
                 and _sha(artifact.read_bytes()) == expected["sha256"],
                 "native resume failed receipt artifact changed")
    _require(all(str(directory / name) in receipt["files"] for name in ("stdout.log", "stderr.log"))
             and (directory / "stdout.log").read_bytes() == b""
             and (directory / "stderr.log").read_bytes() == NATIVE_STDERR,
             "native resume stderr does not prove the exact pre-training rejection")
    checkpoint = Path(command[3])
    _require(checkpoint.resolve() == checkpoint and checkpoint.is_relative_to(suite / "rust"),
             "native resume rejected checkpoint is outside the retained Rust suite")
    config_path = checkpoint / "resolved-config.toml"
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    output = Path(config["output"]["root"]).resolve()
    _require(output == suite / "rust" and config["train"]["seed"] == int(key.rsplit("-s", 1)[1]),
             "native resume output root or seed differs")
    _require(not list(output.glob(f"continuation-*-{row['pid']}-*")),
             "failed native resume PID has a continuation; pre-training rejection is not established")
    newly_stopped = sorted(_stopped_indexes(ledger) - covered)
    _require(newly_stopped, "native resume rejection has no settled sibling cancellation")
    event = dict(kind=NATIVE_REJECTION, failed_indexes=[index], stopped_indexes=newly_stopped,
        cancellation_reason=ledger["reason"], executor_error=error,
        failed_receipt=str(receipt_path.relative_to(suite)), failed_receipt_sha256=_sha(receipt_bytes),
        checkpoint_config_sha256=_sha(config_bytes))
    _validate_abort(ledger, owner, _sha((suite / "suite.json").read_bytes()), native=event)
    _require(all(ledger["commands"][i]["status"] == "stopped"
                 and ledger["commands"][i]["termination_reason"] == ledger["reason"]
                 for i in newly_stopped), "native resume sibling cancellation differs")
    return event


def _hard_event(ledger, owner, suite_sha, clock):
    _validate_clock(clock)
    _require(_finished_failures(ledger) <= _native_permissions(ledger)[0],
             "hard reboot cannot excuse an unrelated completed command failure")
    _require(ledger["status"] in ("ready", "running", "stopped") and owner["status"] == "running"
             and owner["phase"] == "ett" and owner["suite_sha256"] == suite_sha
             and not owner.get("ended_utc"), "hard reboot lacks an unfinished bound executor")
    segments = ledger.get("supervision_segments", [])
    _require(segments, "hard reboot has no durable boot segment; unobserved use is unbounded")
    segment = segments[-1]
    previous = segment["clock"]
    _validate_clock(previous)
    indexes = [i for i, row in enumerate(ledger["commands"]) if row["status"] in ("starting", "running")]
    _require(segment["active_indexes"] == indexes
             and segment["command_count"] == len(ledger["commands"])
             and segment["gpu_seconds_used"] == ledger["gpu_seconds_used"]
             and segment["owner_pid"] == owner["pid"]
             and segment["owner_start_ticks"] == int(owner["process_start_ticks"]),
             "durable boot segment does not bind the unfinished command state")
    _require(clock["boot_id"] != previous["boot_id"] and clock["wall_unix"] >= previous["wall_unix"]
             and clock["boot_started_unix"] + CLOCK_GUARD_SECONDS >= previous["wall_unix"],
             "boot change or bounded non-regressing time evidence is missing")
    _require(all(ledger["commands"][i]["returncode"] is None
                 and not ledger["commands"][i].get("ended_at") for i in indexes),
             "unsettled command contains a claimed exit result")
    upper = max(0., clock["boot_started_unix"] - previous["wall_unix"]) + CLOCK_GUARD_SECONDS
    debit = upper * sum(len(ledger["commands"][i]["gpus"]) for i in indexes)
    _require(math.isfinite(debit) and ledger["gpu_seconds_used"] + debit +
             p3_budget.GPU_STOP_RESERVE_SECONDS < ledger["approval"]["gpu_seconds"],
             "unobserved reboot interval exceeds the remaining approved GPU budget")
    return dict(kind="hard_reboot", stopped_indexes=indexes, recovery_clock=clock,
                unobserved_wall_seconds_upper_bound=upper, unobserved_gpu_seconds=debit)


def _apply_hard_event(commands, record):
    transformed = json.loads(json.dumps(commands))
    for index in record["stopped_indexes"]:
        row = transformed[index]
        _require(row["status"] in ("starting", "running") and row["returncode"] is None,
                 "hard reboot tried to rewrite a settled command")
        row["interruption"] = dict(recovery_directory=record["directory"], observed_status=row["status"],
            unobserved_wall_seconds_upper_bound=record["unobserved_wall_seconds_upper_bound"])
        row["status"] = INTERRUPTED
    return transformed


def _history(suite, ledger, *, allow_new_stops=False):
    info = json.loads((suite / "suite.json").read_bytes())
    suite_sha = _sha((suite / "suite.json").read_bytes())
    _validate_ledger(ledger, info)
    history = ledger.get("recovery_history", [])
    _require(isinstance(history, list), "invalid ETT recovery history")
    covered = set()
    previous_count = 0
    previous_gpu = 0.
    previous_peak = 0
    directories = set()
    verified_failures = set()
    for index, record in enumerate(history):
        relative = Path(record["directory"])
        _require(len(relative.parts) == 2 and relative.parts[0] == "recoveries"
                 and relative.as_posix() not in directories, "invalid or repeated recovery snapshot path")
        directories.add(relative.as_posix())
        archive = suite / relative
        _require(archive.resolve() == archive and not archive.is_symlink(),
                 "recovery snapshot path is not an immutable suite-local directory")
        for name in ("budget.json", "executor.json"):
            _require(not (archive / name).is_symlink(), "recovery snapshot file is a symlink")
        budget_bytes = (archive / "budget.json").read_bytes()
        executor_bytes = (archive / "executor.json").read_bytes()
        _require(_sha(budget_bytes) == record["budget_sha256"] and
                 _sha(executor_bytes) == record["executor_sha256"] and
                 record["suite_sha256"] == suite_sha, "recovery snapshot hash or suite identity differs")
        old = json.loads(budget_bytes)
        owner = json.loads(executor_bytes)
        _validate_ledger(old, info)
        if record.get("kind") == NATIVE_REJECTION:
            event = _native_resume_event(suite, old, owner, info, covered)
            _require(all(record.get(key) == value for key, value in event.items()),
                     "native resume rejection receipt or settlement proof changed")
            verified_failures.update(event["failed_indexes"])
            expected_commands = old["commands"]
            stopped = _stopped_indexes(old)
        elif record.get("kind") == "hard_reboot":
            event = _hard_event(old, owner, suite_sha, record["recovery_clock"])
            _require(all(record.get(key) == value for key, value in event.items()),
                     "hard reboot interval or conservative debit provenance changed")
            expected_commands = _apply_hard_event(old["commands"], record)
            stopped = _stopped_indexes(old) | set(event["stopped_indexes"])
        else:
            stopped = _validate_abort(old, owner, suite_sha)
            cause = _stop_cause(old["reason"], old)
            _require(record.get("kind", "sigterm") == cause and not record.get("unobserved_gpu_seconds"),
                     "settled recovery kind or debit differs")
            expected_commands = old["commands"]
        count = len(old["commands"])
        _require(record["command_count"] == count and count >= previous_count
                 and ledger["commands"][:count] == expected_commands,
                 "recovery command prefix, labels or process identities changed")
        _require(old.get("recovery_history", []) == history[:index], "recovery history chain differs")
        _require(all(old[key] == ledger[key] for key in IDENTITY_FIELDS),
                 "recovery approval or accounting baseline was reset")
        after_charge = old["gpu_seconds_used"] + record.get("unobserved_gpu_seconds", 0.)
        _require(previous_gpu <= old["gpu_seconds_used"] and after_charge <= ledger["gpu_seconds_used"]
                 and previous_peak <= old["disk_peak_bytes"] <= ledger["disk_peak_bytes"],
                 "recovery cumulative counters decreased")
        newly_stopped = stopped - covered
        _require((newly_stopped or record.get("kind") == "hard_reboot")
                 and record["stopped_indexes"] == sorted(newly_stopped)
                 and covered <= stopped, "recovery stopped indexes differ from their immutable prefix")
        if record.get("kind") != "hard_reboot":
            _require(all(old["commands"][i]["status"] == "stopped" and
                         old["commands"][i]["termination_reason"] == old["reason"]
                         for i in newly_stopped), "new stopped commands do not bind this settled interruption")
        covered = stopped
        previous_count, previous_gpu, previous_peak = count, after_charge, old["disk_peak_bytes"]
    _require(covered <= _stopped_indexes(ledger), "a recovered stopped command was rewritten")
    if not allow_new_stops:
        _require(covered == _stopped_indexes(ledger), "stopped command lacks verified recovery history")
        _require(_finished_failures(ledger) == verified_failures,
                 "completed command failure lacks a verified pre-training rejection history")
    return covered


def validate_recovery_history(suite, ledger):
    """Return exactly the stopped command indexes justified by immutable recoveries."""
    return _history(Path(suite).resolve(), ledger)


def _idle(ledger, owner, indexes=None, old_boot_id=None):
    snapshot = p3_budget._gpu_snapshot()
    _require(list(snapshot) == ledger["approval"]["gpu_uuids"] and not any(snapshot.values()),
             "approved physical GPUs are not idle or their identities differ")
    if old_boot_id is not None and _boot_clock()["boot_id"] != old_boot_id:
        return  # PIDs may be reused; a changed kernel boot proves the old processes ended.
    process = p3_budget._proc(owner["pid"])
    _require(not process or process["state"] == "Z" or
             process["start_ticks"] != int(owner["process_start_ticks"]), "old ETT executor is still live")
    for index in _stopped_indexes(ledger) if indexes is None else indexes:
        row = ledger["commands"][index]
        _require(row.get("pgid") is None or not p3_budget._members(row["pgid"]),
                 "stopped ETT process group still has live members")


def _write_snapshot(path, payload):
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        os.fchmod(handle.fileno(), 0o400)


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def reopen(suite):
    """Archive an external interruption and reopen its cumulative, bounded ledger."""
    suite, info = p3.context(suite)
    with (suite / "executor.lock").open("a") as executor_lock, (suite / "budget.lock").open("a") as budget_lock:
        fcntl.flock(executor_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(budget_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget_bytes = (suite / "budget.json").read_bytes()
        executor_bytes = (suite / "executor.json").read_bytes()
        ledger, owner = json.loads(budget_bytes), json.loads(executor_bytes)
        suite_sha = _sha((suite / "suite.json").read_bytes())
        _validate_ledger(ledger, info)
        covered = _history(suite, ledger, allow_new_stops=True)
        unfinished = any(row["status"] in ("starting", "running") for row in ledger["commands"])
        old_boot_id = None
        if unfinished or owner["status"] == "running":
            event = _hard_event(ledger, owner, suite_sha, _boot_clock())
            old_boot_id = ledger["supervision_segments"][-1]["clock"]["boot_id"]
        elif re.match(r"rust-.+: ValueError: command failed; original evidence retained in ", ledger.get("reason") or ""):
            event = _native_resume_event(suite, ledger, owner, info, covered)
        else:
            stopped = _validate_abort(ledger, owner, suite_sha)
            new_indexes = sorted(stopped - covered)
            _require(new_indexes and all(ledger["commands"][i]["status"] == "stopped" and
                     ledger["commands"][i]["termination_reason"] == ledger["reason"] for i in new_indexes),
                     "no new settled external interruption to recover")
            event = dict(kind=_stop_cause(ledger["reason"], ledger), stopped_indexes=new_indexes)
        _require(info["approval"]["gpu_seconds"] - ledger["gpu_seconds_used"] -
                 event.get("unobserved_gpu_seconds", 0.) >
                 p3_budget.GPU_STOP_RESERVE_SECONDS and
                 ledger["disk_peak_bytes"] < info["approval"]["disk_stop_bytes"],
                 "original ETT budget is exhausted")
        idle_indexes = event["stopped_indexes"] + event.get("failed_indexes", [])
        _idle(ledger, owner, idle_indexes, old_boot_id)
        directory = "recoveries/" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex
        archive = suite / directory
        archive.mkdir(parents=True, exist_ok=False)
        _write_snapshot(archive / "budget.json", budget_bytes)
        _write_snapshot(archive / "executor.json", executor_bytes)
        _sync_directory(archive)
        _sync_directory(archive.parent)
        record = dict(format_version=1, directory=directory, suite_sha256=suite_sha,
            budget_sha256=_sha(budget_bytes), executor_sha256=_sha(executor_bytes),
            command_count=len(ledger["commands"]), **event,
            recorded_at=dt.datetime.now(dt.timezone.utc).isoformat())
        if event["kind"] == "hard_reboot":
            ledger["commands"] = _apply_hard_event(ledger["commands"], record)
            ledger["gpu_seconds_used"] += record["unobserved_gpu_seconds"]
        ledger.update(status="ready", reason=None, updated_at=record["recorded_at"],
                      recovery_history=[*ledger.get("recovery_history", []), record])
        validate_recovery_history(suite, ledger)
        _idle(ledger, owner, idle_indexes, old_boot_id)
        _require((suite / "budget.json").read_bytes() == budget_bytes and
                 (suite / "executor.json").read_bytes() == executor_bytes and
                 _sha((suite / "suite.json").read_bytes()) == suite_sha, "ETT recovery inputs changed under lock")
        pending = suite / ("budget-recovery-" + uuid.uuid4().hex + ".pending")
        with pending.open("x") as handle:
            json.dump(ledger, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, suite / "budget.json")
        _sync_directory(suite)
        return record


def recover(suite):
    # The continuation sidecar also resumes valid Rust checkpoints for interrupted cells.
    from p3_ett_continue import run
    return run(suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()
    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    recover(args.suite)


if __name__ == "__main__":
    main()
