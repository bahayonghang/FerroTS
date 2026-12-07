"""Persistent, fail-closed resource accounting for the approved P3 phase.

GPU seconds are reserved-device wall seconds, summed across simultaneous commands.
Disk accounting includes the whole suite and positive net growth of CARGO_TARGET_DIR
and, when requested, the fixed-output workspace quality artifacts. It uses the larger
apparent/allocated total. The early disk stop is a sampled guard, not a filesystem
quota; prlimit enforces the independent per-file write ceiling.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

POLL_SECONDS = .25
GPU_POLL_SECONDS = 1.0
STOP_GRACE_SECONDS = 2.0
GPU_STOP_RESERVE_SECONDS = 30.0
FREE_FLOOR_BYTES = 5 * 2**30
FILE_LIMIT_BYTES = 2 * 2**30


def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _gpu_snapshot():
    """Use the installed NVML client, without initializing CUDA or adding packages."""
    def query(arguments):
        return subprocess.check_output(
            ["nvidia-smi", *arguments, "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip()
    devices = query(["--query-gpu=uuid"]).splitlines()
    result = {uuid.strip(): [] for uuid in devices}
    if not result or len(result) != len(devices):
        raise RuntimeError("NVML returned missing or duplicate physical GPU identities")
    for line in query(["--query-compute-apps=gpu_uuid,pid"]).splitlines():
        uuid, pid = (value.strip() for value in line.split(","))
        if uuid not in result:
            raise RuntimeError("NVML compute process has an unknown physical GPU")
        result[uuid].append(int(pid))
    return result


def _file_bytes(paths):
    sizes = dict(file_count=0, file_bytes=0, allocated_file_bytes=0, max_file_bytes=0)
    for path in paths:
        try:
            stat = path.lstat()
        except FileNotFoundError:
            continue  # Checkpoint pruning may run concurrently.
        if path.is_symlink():
            raise RuntimeError(f"budget file is a symlink: {path}")
        sizes["file_count"] += 1
        sizes["file_bytes"] += stat.st_size
        sizes["allocated_file_bytes"] += stat.st_blocks * 512
        sizes["max_file_bytes"] = max(sizes["max_file_bytes"], stat.st_size)
    return sizes


def _tree_bytes(root):
    def paths():
        if root.is_symlink():
            raise RuntimeError(f"budget directory is a symlink: {root}")
        for parent, directories, files in os.walk(root):
            if any((Path(parent) / name).is_symlink() for name in directories):
                raise RuntimeError(f"budget directory contains a symlink: {parent}")
            yield from (Path(parent) / name for name in files)
    return _file_bytes(paths())


def _quality_bytes(root):
    if root is None:
        return {}
    sizes = {"target/test-artifacts": _tree_bytes(root / "target/test-artifacts")}
    for folder, pattern in (("runs/p2-development", "numerics-*.json"),
                            ("runs/p2-development", "resume-process-*.json"),
                            ("runs/p3-development", "resume-process-*.json")):
        directory = root / folder
        if directory.is_symlink():
            raise RuntimeError(f"quality output directory is a symlink: {directory}")
        sizes[f"{folder}/{pattern}"] = _file_bytes(directory.glob(pattern))
    return sizes


def _proc(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return dict(state=fields[0], pgid=int(fields[2]), session=int(fields[3]),
                    start_ticks=int(fields[19]))
    except (FileNotFoundError, ProcessLookupError):
        return None


def _members(pgid):
    return {int(path.name): state for path in Path("/proc").iterdir()
            if path.name.isdigit() and (state := _proc(int(path.name)))
            and state["pgid"] == pgid and state["state"] != "Z"}


class Budget:
    def __init__(self, suite: Path, approval: dict, target_dir: Path, *, create=False,
                 quality_root: Path | None = None):
        self.suite = Path(suite).resolve()
        self.target_dir = Path(target_dir).resolve()
        self.quality_root = Path(quality_root).resolve() if quality_root is not None else None
        if (self.suite.is_relative_to(self.target_dir)
                or self.target_dir.is_relative_to(self.suite)):
            raise ValueError("suite and build target must be separate directory trees")
        self.approval = json.loads(json.dumps(approval, allow_nan=False))
        seconds = self.approval["gpu_seconds"]
        if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("GPU budget must be positive finite seconds")
        for key in ("disk_bytes", "disk_stop_bytes"):
            if type(self.approval[key]) is not int or self.approval[key] <= 0:
                raise ValueError("disk budgets must be positive integer bytes")
        if self.approval["disk_stop_bytes"] > self.approval["disk_bytes"]:
            raise ValueError("early disk stop exceeds the approved disk ceiling")
        self.uuids = self.approval["gpu_uuids"]
        if (not isinstance(self.uuids, list) or not self.uuids
                or any(not isinstance(uuid, str) or not uuid for uuid in self.uuids)
                or len(set(self.uuids)) != len(self.uuids)):
            raise ValueError("approved physical GPU UUIDs must be ordered and unique")
        self.digest = hashlib.sha256(json.dumps(self.approval, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        self.path = self.suite / "budget.json"
        self._lock = threading.RLock()
        self._stop_lock = threading.Lock()
        self._active = {}
        self._last_sample = -math.inf
        self._owner = (self.suite / "budget.lock").open("a")
        try:
            fcntl.flock(self._owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if create:
                if self.path.exists():
                    raise RuntimeError("budget already exists; creation cannot reset consumption")
                self.state = dict(format_version=1, approval=self.approval,
                    approval_sha256=self.digest, target_dir=str(self.target_dir),
                    target_baseline=_tree_bytes(self.target_dir), gpu_seconds_used=0.,
                    quality_root=str(self.quality_root) if self.quality_root is not None else None,
                    quality_baseline=_quality_bytes(self.quality_root),
                    disk_peak_bytes=0, status="ready", reason=None, commands=[],
                    created_at=_utc())
                self._save()
            else:
                self.state = json.loads(self.path.read_text())
                if (self.state["approval_sha256"] != self.digest
                        or self.state["approval"] != self.approval
                        or self.state["target_dir"] != str(self.target_dir)
                        or self.state.get("quality_root") != (
                            str(self.quality_root) if self.quality_root is not None else None)):
                    raise RuntimeError("persisted budget approval or target identity changed")
                if any(row["status"] in ("starting", "running") for row in self.state["commands"]):
                    self.state.update(status="stopped", reason=
                        "unfinished commands from a prior owner; elapsed GPU use is unknown; manual audit required")
                    self._save()
            self.check()
        except BaseException:
            self.close()
            raise

    def _save(self):
        self.state["updated_at"] = _utc()
        temporary = self.path.with_suffix(".json.pending")
        with temporary.open("w") as handle:
            json.dump(self.state, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)
        directory = os.open(self.suite, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _accrue(self):
        now = time.monotonic()
        for item in self._active.values():
            self.state["gpu_seconds_used"] += (now - item["accounted"]) * len(item["row"]["gpus"])
            item["accounted"] = now
            item["row"]["elapsed_s"] = now - item["started"]

    def _inspect(self, *, force=False):
        if self.state["status"] == "stopped":
            raise RuntimeError(self.state["reason"])
        self._accrue()
        reserved = sum(len(item["row"]["gpus"]) for item in self._active.values())
        if self.state["gpu_seconds_used"] >= self.approval["gpu_seconds"] - reserved * GPU_STOP_RESERVE_SECONDS:
            raise RuntimeError("aggregate GPU wall-second budget reached its early stop reserve")
        now = time.monotonic()
        if not force and now - self._last_sample < GPU_POLL_SECONDS:
            return
        snapshot = _gpu_snapshot()
        if list(snapshot) != self.uuids:
            raise RuntimeError("NVML physical GPU UUID order differs from the approval")
        for item in self._active.values():
            item["row"]["latest_compute_sample"] = dict(sampled_at=_utc(), processes=[])
        for gpu, uuid in enumerate(self.uuids):
            for pid in snapshot[uuid]:
                state = _proc(pid)
                if state is None:
                    continue  # The sampled process has already exited.
                item = self._active.get(state["pgid"])
                if (item is None or state["session"] != state["pgid"]
                        or gpu not in item["row"]["gpus"]):
                    raise RuntimeError(f"foreign or unassigned GPU compute process: {uuid} pid={pid}")
                sample = dict(uuid=uuid, pid=pid, pgid=state["pgid"], start_ticks=state["start_ticks"])
                item["row"]["latest_compute_sample"]["processes"].append(sample)
                # Preserve the last nonempty sample when final inspection sees an exited command.
                item["row"].setdefault("observed_compute_by_gpu", {})[uuid] = sample
        suite = _tree_bytes(self.suite)
        target = _tree_bytes(self.target_dir)
        quality = _quality_bytes(self.quality_root)
        baseline = self.state["target_baseline"]
        used = max(suite[key] + max(0, target[key] - baseline[key]) + sum(
                       max(0, sizes[key] - self.state["quality_baseline"][name][key])
                       for name, sizes in quality.items())
                   for key in ("file_bytes", "allocated_file_bytes"))
        self.state["disk_current_bytes"] = used
        self.state["disk_peak_bytes"] = max(self.state["disk_peak_bytes"], used)
        self.state["disk_sample"] = dict(suite=suite, target=target, quality=quality)
        if max(size["max_file_bytes"] for size in (suite, target, *quality.values())) > FILE_LIMIT_BYTES:
            raise RuntimeError("single file exceeds the 2 GiB write ceiling")
        if used >= self.approval["disk_stop_bytes"]:
            raise RuntimeError("early disk stop reached")
        roots = (self.suite, self.target_dir) + ((self.quality_root,) if self.quality_root else ())
        for root in roots:
            existing = root
            while not existing.exists():
                existing = existing.parent
            if shutil.disk_usage(existing).free < FREE_FLOOR_BYTES:
                raise RuntimeError("filesystem has less than 5 GiB free")
        self._accrue()  # Include the cost of inspection while commands remain active.
        self._last_sample = time.monotonic()
        self._save()
        if self.state["gpu_seconds_used"] >= self.approval["gpu_seconds"] - reserved * GPU_STOP_RESERVE_SECONDS:
            raise RuntimeError("aggregate GPU wall-second budget reached its early stop reserve")

    def check(self):
        try:
            with self._lock:
                self._inspect(force=True)
        except BaseException as error:
            self.cancel(str(error))
            raise

    def _terminate(self, item):
        process, row = item["process"], item["row"]
        leader = _proc(process.pid)
        if leader and leader["start_ticks"] != row["start_ticks"]:
            raise RuntimeError("tracked process identity changed; refusing to signal reused PID")
        def send(sig):
            members = _members(process.pid)
            if any(state["session"] != process.pid for state in members.values()):
                raise RuntimeError("tracked process group identity changed; refusing to signal it")
            if members:
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
        send(signal.SIGTERM)
        deadline = time.monotonic() + STOP_GRACE_SECONDS
        while _members(process.pid) and time.monotonic() < deadline:
            time.sleep(.05)
        send(signal.SIGKILL)
        process.wait(timeout=5)
        deadline = time.monotonic() + 2
        while _members(process.pid) and time.monotonic() < deadline:
            time.sleep(.05)
        if _members(process.pid):
            raise RuntimeError("tracked process group did not stop after SIGKILL")

    def cancel(self, reason):
        with self._stop_lock:
            errors = []
            with self._lock:
                self._accrue()
                if self.state["status"] != "stopped":
                    self.state.update(status="stopped", reason=str(reason))
                active = list(self._active.values())
                for item in active:
                    item["row"]["termination_reason"] = self.state["reason"]
                try:
                    self._save()
                except BaseException as error:
                    errors.append(f"budget persistence failed: {error}")
            for item in active:
                try:
                    self._terminate(item)
                except BaseException as error:
                    errors.append(str(error))
            with self._lock:
                self._accrue()
                if errors:
                    self.state["termination_errors"] = errors
                try:
                    self._save()
                except BaseException as error:
                    errors.append(f"budget persistence failed after termination: {error}")
            if errors:
                raise RuntimeError("; ".join(errors))

    def run(self, command, *, gpus=(), label=None, **arguments):
        gpus = tuple(gpus)
        if (len(set(gpus)) != len(gpus)
                or any(type(gpu) is not int or not 0 <= gpu < len(self.uuids) for gpu in gpus)):
            raise ValueError("gpus must be unique physical indices from the approval")
        if isinstance(command, (str, bytes)):
            raise ValueError("budget commands must use an argv sequence")
        if any(key in arguments for key in ("preexec_fn", "start_new_session", "process_group")) or arguments.get("shell"):
            raise ValueError("budget owns the isolated process group and requires shell=False")
        capture = arguments.pop("capture_output", False)
        check = arguments.pop("check", False)
        timeout = arguments.pop("timeout", None)
        payload = arguments.pop("input", None)
        if capture:
            if "stdout" in arguments or "stderr" in arguments:
                raise ValueError("capture_output conflicts with stdout/stderr")
            arguments.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if payload is not None:
            if "stdin" in arguments:
                raise ValueError("input conflicts with stdin")
            arguments["stdin"] = subprocess.PIPE
        row = None
        process = None
        started = time.monotonic()
        try:
            with self._lock:
                self._inspect(force=True)
                if any(set(gpus) & set(item["row"]["gpus"]) for item in self._active.values()):
                    raise RuntimeError("a physical GPU is already reserved by another P3 command")
                reserved = len(gpus) + sum(len(item["row"]["gpus"]) for item in self._active.values())
                if self.state["gpu_seconds_used"] >= self.approval["gpu_seconds"] - reserved * GPU_STOP_RESERVE_SECONDS:
                    raise RuntimeError("insufficient GPU seconds for the termination reserve")
                row = dict(command=list(map(str, command)), label=label, gpus=list(gpus),
                    gpu_uuids=[self.uuids[gpu] for gpu in gpus], status="starting",
                    started_at=_utc(), elapsed_s=0., returncode=None, termination_reason=None)
                self.state["commands"].append(row)
                self.state["status"] = "running"
                self._save()  # A crash after this point can never reset unmeasured use.
                started = time.monotonic()
                process = subprocess.Popen(["prlimit", f"--fsize={FILE_LIMIT_BYTES}:{FILE_LIMIT_BYTES}",
                    "--core=0:0", "--", *command], start_new_session=True, **arguments)
                identity = _proc(process.pid)
                row.update(status="running", pid=process.pid, pgid=process.pid,
                    start_ticks=identity["start_ticks"] if identity else None)
                self._active[process.pid] = dict(process=process, row=row,
                    started=started, accounted=started)
                self._save()
            while True:
                with self._lock:
                    self._inspect()
                if timeout is not None and time.monotonic() - started >= timeout:
                    raise subprocess.TimeoutExpired(command, timeout)
                wait = POLL_SECONDS if timeout is None else min(POLL_SECONDS,
                    max(0., timeout - (time.monotonic() - started)))
                try:
                    stdout, stderr = process.communicate(input=payload, timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
            if _members(process.pid):
                raise RuntimeError("command exited while descendants remained in its process group")
            with self._lock:
                self._inspect(force=True)
            result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            if check:
                result.check_returncode()
            return result
        except BaseException as error:
            self.cancel(f"{type(error).__name__}: {error}")
            raise
        finally:
            if row is not None:
                with self._lock:
                    self._accrue()
                    if process is not None:
                        self._active.pop(process.pid, None)
                    else:
                        row["elapsed_s"] = time.monotonic() - started
                    row.update(status="finished" if self.state["status"] != "stopped" else "stopped",
                        ended_at=_utc(),
                        returncode=process.returncode if process is not None else None)
                    if not self._active and self.state["status"] != "stopped":
                        self.state["status"] = "ready"
                    self._save()
                    if "result" in locals():
                        result.budget_run = dict(row)

    def close(self):
        if getattr(self, "_owner", None) is not None:
            try:
                if self._active:
                    self.cancel("budget owner closed while commands were still active")
            finally:
                self._owner.close()
                self._owner = None

    def __del__(self):
        if getattr(self, "_owner", None) is not None:
            self._owner.close()
