"""Epoch-boundary recovery for the pinned FP32, single-GPU official Informer runner.

Only this wrapper's own outputs can be resumed. Legacy best weights lack the
optimizer/RNG state. Keep the frozen protocol wrapper and upstream untouched.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import uuid

import run_informer as base
from run_itransformer import digest


def atomic_bytes(path: Path, value: bytes) -> None:
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path: Path, value: dict) -> None:
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2) + "\n").encode())


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError("resumption anchor changed: " + old)
    return source.replace(old, new)


def instrument(source: str) -> str:
    source = replace_once(source, "for epoch in range(self.args.train_epochs):",
        "_resume_epoch = _resume_begin(self, model_optim, early_stopping, path, "
        "(train_loader, vali_loader, test_loader))\n"
        "        for epoch in range(_resume_epoch, self.args.train_epochs):")
    source = replace_once(source, 'print("Early stopping")\n                break',
        'print("Early stopping")\n'
        '                _resume_commit(self, model_optim, early_stopping, path, epoch + 1)\n'
        '                break')
    return replace_once(source, "adjust_learning_rate(model_optim, epoch + 1, self.args)",
        "adjust_learning_rate(model_optim, epoch + 1, self.args)\n"
        "            _resume_commit(self, model_optim, early_stopping, path, epoch + 1)")


def bootstrap() -> str:
    source = replace_once(base.BOOTSTRAP,
        "source = observer.instrument(inspect.getsource(Exp_Long_Term_Forecast.train))",
        "from run_informer_resumable import instrument, begin_state, commit_state\n"
        "source = instrument(observer.instrument(inspect.getsource(Exp_Long_Term_Forecast.train)))")
    return replace_once(source, "_p2_checkpoint=observer.checkpoint)",
        "_p2_checkpoint=observer.checkpoint, _resume_begin=begin_state, _resume_commit=commit_state)")


def runtime_identity(experiment) -> dict:
    import numpy as np
    import torch
    device = torch.cuda.get_device_properties(experiment.device)
    return dict(args=vars(experiment.args), python=sys.version, numpy=np.__version__,
        torch=torch.__version__, torch_sha=torch.version.git_version, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), device=str(device.uuid),
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        identity_sha256=digest(Path("resume-identity.json")))


def read_state(root: Path) -> tuple[dict, dict]:
    import torch
    pointer = json.loads((root / "current.json").read_text())
    name = pointer["generation"]
    if Path(name).name != name or not name.startswith("generation-"):
        raise ValueError("invalid checkpoint generation")
    payload = root / name / "state.pt"
    if digest(payload) != pointer["sha256"]:
        raise ValueError("checkpoint digest mismatch; refusing fallback")
    state = torch.load(payload, map_location="cpu", weights_only=False)
    if state["format_version"] != 1 or state["next_epoch"] != pointer["next_epoch"]:
        raise ValueError("checkpoint metadata mismatch")
    return state, pointer


def begin_state(experiment, optimizer, early, path, loaders) -> int:
    import numpy as np
    import torch
    args = experiment.args
    if (args.use_amp or args.itr != 1 or args.num_workers != 0 or args.use_multi_gpu
            or not args.is_training or args.task_name != "long_term_forecast"):
        raise ValueError("resume requires the single-GPU FP32 ETT protocol, itr=1, workers=0")
    if args.gpu != 0 or torch.cuda.device_count() != 1:
        raise ValueError("resume requires one visible CUDA device addressed as logical gpu 0")
    for loader in loaders:
        if loader.generator is not None or getattr(loader.sampler, "generator", None) is not None:
            raise ValueError("unexpected explicit DataLoader RNG")
    root = Path("resume-state")
    root.mkdir(exist_ok=True)
    descriptor = os.open(root.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    experiment._resume_runtime = runtime_identity(experiment)
    if not (root / "current.json").exists():
        if (root / "initialized.json").exists():
            raise ValueError("initialized checkpoint pointer missing; refusing restart")
        commit_state(experiment, optimizer, early, path, 0)
        atomic_json(root / "initialized.json", {"format_version": 1})
        return 0
    state, pointer = read_state(root)
    if state["runtime"] != experiment._resume_runtime or state["checkpoint_path"] != path:
        raise ValueError("runtime, data, source, arguments or checkpoint identity changed")
    experiment.model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    early.__dict__.clear()
    early.__dict__.update(state["early_stopping"])
    best = Path(path) / "checkpoint.pth"
    if state["best_checkpoint"] is not None:
        atomic_bytes(best, state["best_checkpoint"])
    elif best.exists():
        best.unlink()
    # The previous segment log is archived by the parent before this rollback.
    for name, content in state["committed_files"].items():
        # stdout is open with O_APPEND in the parent. Rewrite the same inode,
        # otherwise subsequent child output would go into an unlinked file.
        with Path(name).open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    atomic_json(Path("resume-segment.json"), dict(resumed=True,
        next_epoch=state["next_epoch"], checkpoint_sha256=pointer["sha256"],
        early_stop=early.early_stop))
    return args.train_epochs if early.early_stop else state["next_epoch"]


def commit_state(experiment, optimizer, early, path, next_epoch) -> None:
    import numpy as np
    import torch
    root = Path("resume-state")
    root.mkdir(exist_ok=True)
    torch.cuda.synchronize(experiment.device)
    sys.stdout.flush()
    sys.stderr.flush()
    best = Path(path) / "checkpoint.pth"
    state = dict(format_version=1, next_epoch=next_epoch,
        checkpoint_path=path, runtime=experiment._resume_runtime,
        model=experiment.model.state_dict(), optimizer=optimizer.state_dict(),
        early_stopping=dict(early.__dict__),
        best_checkpoint=best.read_bytes() if best.exists() else None,
        committed_files={name: Path(name).read_bytes() if Path(name).exists() else b""
            for name in ("stdout.log", "performance.jsonl")},
        rng=dict(python=random.getstate(), numpy=np.random.get_state(),
            torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
    generation = root / ("generation-" + uuid.uuid4().hex)
    generation.mkdir()
    payload = generation / "state.pt"
    with payload.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(generation, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    pointer = dict(format_version=1, generation=generation.name,
        sha256=digest(payload), bytes=payload.stat().st_size, next_epoch=next_epoch)
    atomic_json(root / "current.json", pointer)
    # Keep one committed full state; interrupted writes never replace its pointer.
    for previous in root.glob("generation-*"):
        if previous != generation:
            shutil.rmtree(previous)


def identity(seed: int, normalized: list[str], data: Path) -> dict:
    return dict(format_version=1, model="Informer", seed=seed,
        upstream_sha=base.UPSTREAMS["Time-Series-Library"][1],
        wrapper_sha256=digest(base.__file__), checkpoint_wrapper_sha256=digest(__file__),
        observer_sha256=digest(base.ROOT / "tools/reference/p2_observer.py"),
        data_sha256=digest(data), arguments=normalized,
        source_hashes={str(p.relative_to(base.UPSTREAM)): digest(p)
            for p in sorted(base.UPSTREAM.rglob("*.py"))})


def run(seed: int, arguments: list[str], destination: Path, *, replay_completed: bool = False) -> int:
    sha = base.UPSTREAMS["Time-Series-Library"][1]
    if (base.git("rev-parse", "HEAD", cwd=base.UPSTREAM) != sha
            or base.git("status", "--porcelain", "--untracked-files=all", cwd=base.UPSTREAM)):
        raise ValueError("reference requires the clean pinned TSLib checkout")
    normalized, data = base.prepare(arguments)
    destination = destination.resolve()
    if not destination.is_relative_to((base.ROOT / "runs").resolve()):
        raise ValueError("reference output must be inside ignored runs/")
    normalized.extend(["--checkpoints", str(destination / "checkpoints") + os.sep])
    expected = identity(seed, normalized, data)
    if (destination.exists() and not (destination / "resume-identity.json").is_file()
            and any(p.name not in {"resume.lock", "resume-identity.json.pending"}
                for p in destination.iterdir())):
        raise ValueError("legacy output has no full-state resume identity; preserve it and use a new output")
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "resume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = destination / "resume-identity.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != expected:
                raise ValueError("resume identity mismatch")
        else:
            atomic_json(identity_path, expected)
        return run_locked(destination, normalized, expected, replay_completed=replay_completed)


def run_locked(destination: Path, normalized: list[str], expected: dict, *, replay_completed: bool = False) -> int:
    receipt_path = destination / "receipt.json"
    previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    if previous and previous["status"] == "completed":
        for name, artifact in previous["artifacts"].items():
            if digest(destination / name) != artifact["sha256"]:
                raise ValueError("completed output artifact changed: " + name)
        if not replay_completed:
            print(json.dumps(dict(output=str(destination), status="completed", reused=True)))
            return 0
        state, _ = read_state(destination / "resume-state")
        if not state["early_stopping"]["early_stop"] and state["next_epoch"] < state["runtime"]["args"]["train_epochs"]:
            raise ValueError("completed replay requires a training-complete checkpoint")
    segment = destination / "resume-segments" / uuid.uuid4().hex
    segment.mkdir(parents=True)
    for name in ("receipt.json", "stdout.log", "performance.jsonl", "resume-segment.json",
            "environment.json", "resolved-args.json"):
        if (destination / name).exists():
            shutil.copyfile(destination / name, segment / ("previous-" + name))
    command = [sys.executable, "-c", bootstrap(), str(base.UPSTREAM / "run.py"),
        str(expected["seed"]), *normalized]
    receipt = dict(expected, command=command, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        status="running", exit_code=None, checkpoint_protocol="official-epoch-v1",
        replay_completed=replay_completed,
        segment=str(segment.relative_to(destination)),
        parent_receipt_sha256=digest(segment / "previous-receipt.json") if previous else None,
        prior_elapsed_seconds=(previous.get("prior_elapsed_seconds", 0) + previous.get("elapsed_seconds", 0)) if previous else 0)
    atomic_json(receipt_path, receipt)
    for name in ("results", "test_results", "result_long_term_forecast.txt"):
        if (destination / name).exists():
            (destination / name).rename(segment / name)
    begin = time.perf_counter()
    process = None
    try:
        with (destination / "stdout.log").open("ab", buffering=0) as log:
            process = subprocess.Popen(command, cwd=destination,
                env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                    FERROTS_REFERENCE_TOOLS=str(base.ROOT / "tools/reference")),
                stdout=log, stderr=subprocess.STDOUT)
            receipt["exit_code"] = process.wait()
        receipt["status"] = "completed" if receipt["exit_code"] == 0 else "failed"
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            receipt["exit_code"] = process.returncode
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        receipt["elapsed_seconds"] = time.perf_counter() - begin
        receipt["ended_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        state_pointer = destination / "resume-state/current.json"
        receipt["checkpoint"] = json.loads(state_pointer.read_text()) if state_pointer.exists() else None
        resumed = destination / "resume-segment.json"
        receipt["restoration"] = json.loads(resumed.read_text()) if resumed.exists() else {"resumed": False}
        receipt["artifacts"] = {str(p.relative_to(destination)): dict(bytes=p.stat().st_size, sha256=digest(p))
            for p in sorted(destination.rglob("*")) if p.is_file() and p != receipt_path}
        atomic_json(receipt_path, receipt)
    print(json.dumps(dict(output=str(destination), status=receipt["status"], exit_code=receipt["exit_code"])))
    return receipt["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-completed", action="store_true",
        help="replay final evaluation from the committed RNG state, without training")
    parser.add_argument("run_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    official = args.run_args[1:] if args.run_args[:1] == ["--"] else args.run_args
    sys.exit(run(args.seed, official, args.output, replay_completed=args.replay_completed))
