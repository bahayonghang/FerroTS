"""One-update, two-process official Informer backward probe (development only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/reference"))
sys.path.insert(0, str(ROOT / "tools/validation"))
import p3_official_trajectory as previous
import run_informer
from p1_acceptance import sha256, source_snapshot, write_json
from p3_official_trajectory_compare import verify_receipt

OLD = ROOT / "runs/p3-development/20261019-official-trajectory"
SOURCE_SHA = previous.SOURCE_SHA
DATA_SHA = previous.DATA_SHA
MAX_BYTES = 1_000_000_000
MAX_SECONDS = 900

# The old bootstrap supplies the exact pinned runner and train-loop insertion
# points. Only its process-local observation body is replaced here.
HOOK = r'''
import hashlib, json, os, time
import numpy as np
from pathlib import Path
from torch import nn

_diag_dir = Path(os.environ['FERROTS_TRAJECTORY_DIR'])
_diag_dir.mkdir(parents=True, exist_ok=True)
_diag_step = None
_diag_row = None
_diag_arrays = {}
_diag_raw = {}
_diag_counts = {}

def _diag_hash(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return dict(shape=list(array.shape), dtype=str(array.dtype),
                sha256=hashlib.sha256(array.tobytes()).hexdigest())

def _diag_record(name, tensor, raw=False):
    _diag_row['tensors'][name] = _diag_hash(tensor)
    if raw:
        _diag_raw[name] = tensor.detach().cpu().contiguous().numpy().copy()

def _diag_rng():
    return dict(cpu=_diag_hash(torch.get_rng_state()),
                cuda=_diag_hash(torch.cuda.get_rng_state(0)))

_diag_original_init = Exp_Long_Term_Forecast.__init__
def _diag_init(self, args):
    before = dict(cpu=_diag_hash(torch.get_rng_state()),
                  numpy=hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest())
    _diag_original_init(self, args)
    state = self.model.state_dict()
    initial = dict(before=before, after=_diag_rng(),
        state={name: _diag_hash(value) for name, value in sorted(state.items())},
        precision=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            amp=args.use_amp), device=str(self.device))
    (_diag_dir / 'initial.json').write_text(json.dumps(initial, sort_keys=True))
    torch.save(state, _diag_dir / 'initial-state.pth')
    baseline = os.environ.get('FERROTS_BASELINE_INITIAL')
    if baseline and initial != json.loads(Path(baseline).read_text()):
        (_diag_dir / 'precondition-failure.json').write_text(
            json.dumps(dict(field='initial', current=initial,
                            expected=json.loads(Path(baseline).read_text())), sort_keys=True))
        raise SystemExit(0)
Exp_Long_Term_Forecast.__init__ = _diag_init

_diag_original_randint = torch.randint
def _diag_randint(*args, **kwargs):
    result = _diag_original_randint(*args, **kwargs)
    if _diag_step is not None:
        name = 'sample.%02d' % sum(k.startswith('sample.') for k in _diag_arrays)
        _diag_arrays[name] = result.detach().cpu().contiguous().numpy().copy()
        _diag_row['sampling'][name] = _diag_hash(result)
    return result
torch.randint = _diag_randint

_diag_original_topk = torch.Tensor.topk
def _diag_topk(self, *args, **kwargs):
    result = _diag_original_topk(self, *args, **kwargs)
    if _diag_step is not None:
        name = 'm_top.%02d' % sum(k.startswith('m_top.') for k in _diag_arrays)
        _diag_arrays[name] = result.indices.detach().cpu().contiguous().numpy().copy()
        _diag_row['sampling'][name] = _diag_hash(result.indices)
    return result
torch.Tensor.topk = _diag_topk

_diag_original_dropout = nn.Dropout.forward
def _diag_dropout(self, input):
    if _diag_step is None or not self.training or self.p == 0:
        return _diag_original_dropout(self, input)
    state = torch.cuda.get_rng_state(input.device) if input.is_cuda else torch.get_rng_state()
    try:
        mask = _diag_original_dropout(self, torch.ones_like(input)) != 0
    finally:
        if input.is_cuda:
            torch.cuda.set_rng_state(state, input.device)
        else:
            torch.set_rng_state(state)
    result = _diag_original_dropout(self, input)
    name = 'dropout.%02d' % sum(k.startswith('dropout.') for k in _diag_arrays)
    array = mask.detach().cpu().contiguous().numpy()
    _diag_arrays[name] = np.packbits(array.reshape(-1))
    _diag_row['sampling'][name] = dict(shape=list(array.shape), value=_diag_hash(mask))
    return result
nn.Dropout.forward = _diag_dropout

def _diag_module(name, conv):
    def observe(module, inputs, output):
        if _diag_step is None:
            return
        number = _diag_counts.get(name, 0)
        _diag_counts[name] = number + 1
        label = 'module.%s.%02d' % (name, number)
        tensor = output[0] if isinstance(output, tuple) else output
        if isinstance(tensor, torch.Tensor):
            _diag_record(label + '.output', tensor)
            if tensor.requires_grad:
                tensor.register_hook(lambda grad, key=label: _diag_record(key + '.output_grad', grad, conv))
        if conv:
            value = inputs[0]
            _diag_record(label + '.input', value, True)
            if value.requires_grad:
                value.register_hook(lambda grad, key=label: _diag_record(key + '.input_grad', grad, True))
    return observe

def _diag_prepare(model, optimizer):
    from layers.SelfAttention_Family import ProbAttention
    for name, module in model.model.named_modules():
        conv = isinstance(module, nn.Conv1d)
        if isinstance(module, (nn.Conv1d, nn.BatchNorm1d, nn.Linear, nn.LayerNorm, ProbAttention)):
            module.register_forward_hook(_diag_module(name, conv))

def _diag_begin(model, epoch, index, batch_x, batch_y, batch_x_mark, batch_y_mark, optimizer):
    global _diag_step, _diag_row, _diag_arrays, _diag_raw, _diag_counts, _diag_started
    if epoch != 0 or index != 0:
        raise RuntimeError('backward probe permits only first update')
    _diag_step = 1
    _diag_started = time.perf_counter()
    _diag_arrays, _diag_raw, _diag_counts = {}, {}, {}
    _diag_row = dict(step=1, epoch=1, batch=1, tensors={}, sampling={},
        rng_before=_diag_rng(),
        state_before={n: _diag_hash(v) for n, v in sorted(model.model.state_dict().items())},
        input={n: _diag_hash(v) for n, v in [('x', batch_x), ('y', batch_y),
            ('x_mark', batch_x_mark), ('y_mark', batch_y_mark)]})
    for name, value in [('x', batch_x), ('y', batch_y), ('x_mark', batch_x_mark), ('y_mark', batch_y_mark)]:
        _diag_record('input.' + name, value, True)

def _diag_forward(model, output):
    _diag_record('forward', output)
    _diag_row['rng_after_forward'] = _diag_rng()
    _diag_row['state_after_forward'] = {
        n: _diag_hash(v) for n, v in sorted(model.model.state_dict().items())}
    baseline = os.environ.get('FERROTS_BASELINE_STEP')
    if baseline:
        old = json.loads(Path(baseline).read_text())
        for field in ('rng_before', 'state_before', 'input', 'sampling',
                      'rng_after_forward', 'state_after_forward'):
            if _diag_row[field] != old[field]:
                (_diag_dir / 'precondition-failure.json').write_text(
                    json.dumps(dict(field=field, current=_diag_row[field], expected=old[field]),
                               sort_keys=True))
                raise SystemExit(0)
        for name, value in _diag_row['tensors'].items():
            if name.endswith(('.input', '.output')) or name == 'forward':
                if value != old['tensors'].get(name):
                    (_diag_dir / 'precondition-failure.json').write_text(
                        json.dumps(dict(field=name, current=value,
                                        expected=old['tensors'].get(name)), sort_keys=True))
                    raise SystemExit(0)

def _diag_backward(model, loss):
    _diag_record('loss', loss)
    _diag_row['loss_value'] = float(loss.detach().item())
    for name, parameter in sorted(model.model.named_parameters()):
        if parameter.grad is not None:
            _diag_record('weight_grad.' + name, parameter.grad,
                         name.endswith('Conv.weight') or '.downConv.weight' in name)

def _diag_after_update(model, optimizer):
    _diag_row['rng_after_update'] = _diag_rng()
    _diag_row['state_after_update'] = {
        n: _diag_hash(v) for n, v in sorted(model.model.state_dict().items())}
    _diag_row['optimizer_after'] = {
        name: {key: _diag_hash(value) if isinstance(value, torch.Tensor) else value
               for key, value in sorted(optimizer.state.get(parameter, {}).items())}
        for name, parameter in sorted(model.model.named_parameters())}
    _diag_row['elapsed_seconds'] = time.perf_counter() - _diag_started
    np.savez_compressed(_diag_dir / 'sampling-001.npz', **_diag_arrays)
    np.savez_compressed(_diag_dir / 'backward-001.npz', **_diag_raw)
    pending = _diag_dir / 'step-001.json.pending'
    pending.write_text(json.dumps(_diag_row, sort_keys=True, allow_nan=False))
    pending.rename(_diag_dir / 'step-001.json')
    raise SystemExit(0)
'''


def attempt_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def estimate() -> dict:
    """Conservative one-update bound from the retained old tensor inventory."""
    import torch
    old = torch.load(OLD / "attempt-001/trace/step-001.pth", map_location="cpu", weights_only=True)
    initial = (OLD / "attempt-001/trace/initial-state.pth").stat().st_size
    inputs = sum(old["tensors"][n].numel() * old["tensors"][n].element_size()
                 for n in ("input.x", "input.y"))
    conv_outputs = sum(t.numel() * t.element_size() for n, t in old["tensors"].items()
                       if n.startswith("op.") and ("Conv" in n or ".conv" in n))
    conv_weights = sum(t.numel() * t.element_size() for n, t in old["gradients"].items()
                       if "Conv.weight" in n or ".downConv.weight" in n or ".conv" in n)
    # Raw: input + four marks, Conv inputs/outputs and their cotangents, weights.
    # Double the observed Conv output footprint to cover input views and
    # repeated calls, then add 100 MB for compressed archives/JSON/receipts.
    projected = initial + 4 * inputs + 4 * conv_outputs + 2 * conv_weights + 100_000_000
    return dict(initial_bytes=initial, inputs_bytes=inputs,
                conv_outputs_bytes=conv_outputs, conv_weight_bytes=conv_weights,
                projected_bytes_per_attempt=projected,
                projected_bytes_total=2 * projected,
                available_bytes=shutil.disk_usage(ROOT).free)


def worker(attempt: Path) -> None:
    previous.HOOK = HOOK
    run_informer.BOOTSTRAP = previous.bootstrap()
    arguments = previous.official_arguments("ETTh2", 96, "trajectory_ETTh2_h96_s2023")
    raise SystemExit(run_informer.run(2023, arguments, attempt / "official"))


def launch(attempt: Path) -> dict:
    attempt = attempt.resolve()
    attempt.mkdir()
    trace = attempt / "trace"
    started = time.monotonic()
    environment = dict(os.environ, FERROTS_TRAJECTORY_DIR=str(trace))
    if attempt.name == "attempt-002":
        environment["FERROTS_BASELINE_STEP"] = str(attempt.parent / "attempt-001/trace/step-001.json")
        environment["FERROTS_BASELINE_INITIAL"] = str(attempt.parent / "attempt-001/trace/initial.json")
    with (attempt / "launcher.log").open("w") as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                    "--worker", str(attempt)], cwd=ROOT,
                                   env=environment,
                                   stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.monotonic() - started > MAX_SECONDS or attempt_bytes(attempt) > MAX_BYTES:
                process.terminate()
                process.wait(timeout=10)
                raise RuntimeError("official process exceeded time or disk limit")
            time.sleep(0.2)
        code = process.returncode
    result = dict(exit_code=code, wall_seconds=time.monotonic() - started,
                  bytes=attempt_bytes(attempt), step_files=len(list(trace.glob("step-*.json"))))
    write_json(attempt / "cost.json", result)
    if result["bytes"] > MAX_BYTES or code != 0 or (result["step_files"] != 1 and
         not (trace / "precondition-failure.json").is_file()):
        raise RuntimeError(f"attempt exceeded limits or failed: {result}")
    return result


def compare(directory: Path) -> dict:
    import numpy as np
    from p3_official_trajectory_compare import verify_initial_snapshot
    attempts = [directory / f"attempt-{i:03d}" for i in (1, 2)]
    receipts = [verify_receipt(p) for p in attempts]
    for key in ("upstream_sha", "source_hashes", "data_sha256", "wrapper_sha256", "observer_sha256"):
        if receipts[0][key] != receipts[1][key]:
            raise ValueError(f"official identities differ: {key}")
    environments = [json.loads((p / "official/environment.json").read_text()) for p in attempts]
    if environments[0] != environments[1]:
        raise ValueError("official environments differ")
    arguments = [json.loads((p / "official/resolved-args.json").read_text()) for p in attempts]
    for value in arguments:
        value.pop("checkpoints", None)
    if arguments[0] != arguments[1]:
        raise ValueError("official arguments differ beyond checkpoint path")
    commands = [json.loads((p / "official/receipt.json").read_text())["command"] for p in attempts]
    if commands[0][2] != commands[1][2]:
        raise ValueError("executed bootstrap bodies differ")
    initials = [json.loads((p / "trace/initial.json").read_text()) for p in attempts]
    for p, row in zip(attempts, initials):
        verify_initial_snapshot(p / "trace", row)
    rows = [json.loads((p / "trace/step-001.json").read_text()) for p in attempts]
    for p, row in zip(attempts, rows):
        with np.load(p / "trace/sampling-001.npz") as raw:
            if set(raw.files) != set(row["sampling"]):
                raise ValueError("sampling keys differ from row")
            for name in raw.files:
                value = raw[name]
                recorded = row["sampling"][name]
                if name.startswith("dropout."):
                    value = np.unpackbits(value, count=int(np.prod(recorded["shape"]))).reshape(recorded["shape"]).astype(bool)
                    recorded = recorded["value"]
                if hashlib.sha256(value.tobytes()).hexdigest() != recorded["sha256"]:
                    raise ValueError(f"sampling hash mismatch: {name}")
        with np.load(p / "trace/backward-001.npz") as raw:
            for name in raw.files:
                array = raw[name]
                recorded = row["tensors"][name]
                if list(array.shape) != recorded["shape"] or str(array.dtype) != recorded["dtype"] or hashlib.sha256(array.tobytes()).hexdigest() != recorded["sha256"]:
                    raise ValueError(f"raw backward tensor hash mismatch: {name}")
    sampling = dict(keys=len(rows[0]["sampling"]),
                    first_difference=previous.first_difference(rows[0]["sampling"], rows[1]["sampling"]),
                    sample_calls=sum(n.startswith("sample.") for n in rows[0]["sampling"]),
                    m_top_calls=sum(n.startswith("m_top.") for n in rows[0]["sampling"]),
                    dropout_masks=sum(n.startswith("dropout.") for n in rows[0]["sampling"]))
    checks = [("initial", initials[0], initials[1])]
    for key in ("rng_before", "state_before", "input", "sampling", "rng_after_forward",
                "state_after_forward", "loss_value"):
        checks.append((key, rows[0][key], rows[1][key]))
    pre = next((name + "." + diff for name, a, b in checks
                if (diff := previous.first_difference(a, b))), None)
    tensors_a, tensors_b = rows[0]["tensors"], rows[1]["tensors"]
    forward = next((name for name in sorted(set(tensors_a) | set(tensors_b))
                    if name.endswith((".output", ".input")) or name in ("forward", "loss")
                    if tensors_a.get(name) != tensors_b.get(name)), None)
    backward = [name for name in sorted(set(tensors_a) | set(tensors_b))
                if (name.startswith("weight_grad.") or name.endswith((".input_grad", ".output_grad")))
                and tensors_a.get(name) != tensors_b.get(name)]
    raw_differences = []
    with np.load(attempts[0] / "trace/backward-001.npz") as a, np.load(attempts[1] / "trace/backward-001.npz") as b:
        if set(a.files) != set(b.files):
            raise ValueError("raw tensor keys differ")
        for name in sorted(a.files):
            if not np.array_equal(a[name], b[name]):
                delta = np.abs(a[name].astype(np.float64) - b[name].astype(np.float64))
                raw_differences.append(dict(name=name, unequal=int(np.count_nonzero(a[name] != b[name])),
                                            max_abs=float(delta.max()), mean_abs=float(delta.mean())))
    updated = next((name for name in sorted(rows[0]["state_after_update"])
                    if rows[0]["state_after_update"][name] != rows[1]["state_after_update"][name]), None)
    optimizer_difference = previous.first_difference(rows[0]["optimizer_after"], rows[1]["optimizer_after"])
    token_outputs = [n for n in backward if 'value_embedding.tokenConv' in n and n.endswith('.output_grad')]
    token_weights = [n for n in backward if 'value_embedding.tokenConv.weight' in n]
    if pre or forward:
        location = "before_backward"
    elif token_outputs:
        location = "before_tokenConv_backward_weight"
    elif token_weights:
        location = "tokenConv_backward_weight_observed"
    elif backward:
        location = "other_backward_node"
    else:
        location = "backward_difference_not_reproduced"
    report = dict(precondition_difference=pre, forward_difference=forward,
                  sampling=sampling, backward_differences=backward,
                  location=location, raw_differences=raw_differences,
                  updated_state_first_difference=updated,
                  optimizer_first_difference=optimizer_difference,
                  loss=[r["loss_value"] for r in rows],
                  environment_equal=True, arguments_equal_except_checkpoints=True,
                  executed_bootstrap_sha256=hashlib.sha256(commands[0][2].encode()).hexdigest(),
                  receipts=[{k: v for k, v in r.items() if k != "source_hashes"} for r in receipts],
                  attempt_manifest=[{str(f.relative_to(p)): sha256(f) for f in sorted(p.rglob("*")) if f.is_file()}
                                    for p in attempts])
    return report


def run(output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    if not output.resolve().is_relative_to((ROOT / "runs/p3-development").resolve()):
        raise ValueError("output must be under runs/p3-development")
    source = source_snapshot()
    if source["source_sha256"] != SOURCE_SHA or sha256(ROOT / "data/ETT-small/ETTh2.csv") != DATA_SHA:
        raise ValueError("runtime or data identity drift")
    budget = estimate()
    if (budget["projected_bytes_per_attempt"] > MAX_BYTES or
            budget["projected_bytes_total"] > 2 * MAX_BYTES or
            budget["available_bytes"] < budget["projected_bytes_total"]):
        raise RuntimeError(f"static disk preflight failed: {budget}")
    output.mkdir(parents=True)
    write_json(output / "preflight.json", dict(source=source, data_sha256=DATA_SHA,
        script_sha256=sha256(Path(__file__)), old_capture_sha256=sha256(OLD / "capture-source.py"),
        budget=budget, limits=dict(processes=2, updates_per_process=1,
            seconds_per_process=MAX_SECONDS, bytes_per_attempt=MAX_BYTES, bytes_total=2*MAX_BYTES)))
    shutil.copy2(Path(__file__), output / "capture-source.py")
    costs = []
    for index in (1, 2):
        if index == 2 and (costs[0]["bytes"] * 2 > 2 * MAX_BYTES or
                           shutil.disk_usage(ROOT).free < costs[0]["bytes"]):
            raise RuntimeError("first attempt cost leaves insufficient second-attempt budget")
        costs.append(launch(output / f"attempt-{index:03d}"))
        if index == 2 and (output / "attempt-002/trace/precondition-failure.json").is_file():
            write_json(output / "costs.json", costs)
            write_json(output / "precondition-failure.json", json.loads(
                (output / "attempt-002/trace/precondition-failure.json").read_text()))
            return
    write_json(output / "costs.json", costs)
    write_json(output / "comparison.json", compare(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--worker", type=Path)
    group.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.compare:
        print(json.dumps(compare(args.compare), sort_keys=True))
    else:
        run(args.output)


if __name__ == "__main__":
    main()
