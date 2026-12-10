"""Independent WaveForM reference: bounded development and approved ETT runs.

Each invocation creates a new immutable attempt; the ETT controller owns budgets.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
from safetensors.torch import save_file
import torch

from waveform_data import ROOT, digest, load_dataset


def write_json(path: Path, value) -> None:
    """Publish complete JSON atomically, retaining prior content on failure."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    content = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    stream = temporary.open("x", encoding="utf-8")
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def synchronize(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def setup(args) -> tuple[torch.device, dict]:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the reference runner requires explicitly available CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    properties = torch.cuda.get_device_properties(device)
    uuid = "GPU-" + str(properties.uuid).removeprefix("GPU-")
    if args.expected_gpu_uuid and uuid.lower() != args.expected_gpu_uuid.lower():
        raise RuntimeError(f"CUDA UUID mismatch: requested {args.expected_gpu_uuid}, found {uuid}")
    torch.cuda.reset_peak_memory_stats(device)
    return device, dict(python=sys.version, torch=torch.__version__, torch_sha=torch.version.git_version,
                        cuda=torch.version.cuda, numpy=np.__version__, device=str(device),
                        gpu_name=properties.name, gpu_uuid=uuid, dtype="float32", tf32=False,
                        cudnn=torch.backends.cudnn.version(), cudnn_deterministic=True,
                        cudnn_benchmark=False, interpreter_sha256=digest(Path(sys.executable).resolve()),
                        packages={dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()},
                        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


def checkpoint(destination, model, optimizer, epoch, best_epoch, best_loss, stale, generator,
               histories=None, optimizer_steps=None):
    directory = destination / "checkpoints" / f"epoch-{epoch:03d}"
    if directory.exists():
        raise FileExistsError(directory)
    staging = directory.with_name(f".{directory.name}.staging")
    staging.mkdir(parents=True, exist_ok=False)
    save_file({name: value.detach().cpu().contiguous() for name, value in model.named_parameters()},
              staging / "model.safetensors")
    torch.save(dict(optimizer=optimizer.state_dict(), epoch=epoch, best_epoch=best_epoch,
                    best_loss=best_loss, stale=stale, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(), shuffle_rng=generator.get_state(),
                    numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                    optimizer_steps=optimizer_steps, next_epoch=epoch + 1,
                    scheduler="type1", boundary="after_validation_before_next_epoch"), staging / "state.pt")
    if histories is not None:
        write_json(staging / "history.json", histories)
    for path in staging.iterdir():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    write_json(staging / "manifest.json", dict(format_version=1, epoch=epoch,
               files={path.name: dict(bytes=path.stat().st_size, sha256=digest(path))
                      for path in staging.iterdir() if path.is_file()}))
    os.rename(staging, directory)
    sync_directory(directory.parent)
    relative = str(directory.relative_to(destination))
    write_json(destination / f"last-{epoch:03d}.json", dict(epoch=epoch, path=relative))
    if best_epoch == epoch:
        write_json(destination / f"best-{epoch:03d}.json", dict(epoch=epoch, path=relative, validation_mse=best_loss))
    return directory


@torch.no_grad()
def evaluate(model, data, origins, horizon, device, original_units=False):
    model.eval()
    count = 0
    squared = torch.zeros(len(data.columns), dtype=torch.float64, device=device)
    absolute = torch.zeros_like(squared)
    raw_squared = torch.zeros_like(squared)
    raw_absolute = torch.zeros_like(squared)
    scale = torch.as_tensor(data.scale, dtype=torch.float64, device=device)
    for start in range(0, len(origins), 32):
        x, y = data.batch(origins[start:start + 32], horizon)
        prediction = model(torch.from_numpy(x).to(device))
        error = prediction.double() - torch.from_numpy(y).to(device).double()
        squared += error.square().sum(dim=(0, 1))
        absolute += error.abs().sum(dim=(0, 1))
        if original_units:
            raw_error = error * scale
            raw_squared += raw_error.square().sum(dim=(0, 1))
            raw_absolute += raw_error.abs().sum(dim=(0, 1))
        count += error.shape[0] * error.shape[1]
    if count == 0:
        raise ValueError("evaluation has zero valid elements")
    result = dict(windows=len(origins), samples=len(origins), elements=count * len(data.columns),
                  batches=(len(origins) + 31) // 32, tail_batch_size=(len(origins) - 1) % 32 + 1,
                  mse=(squared.sum() / (count * len(data.columns))).item(),
                  mae=(absolute.sum() / (count * len(data.columns))).item())
    if original_units:
        result["original_units"] = {name: dict(rmse=(raw_squared[i] / count).sqrt().item(),
                                                mae=(raw_absolute[i] / count).item())
                                    for i, name in enumerate(data.columns)}
    return result


def smoke(args, destination, device, receipt):
    from safetensors.torch import load_file
    from waveform import WaveForM

    data = load_dataset(args.dataset)
    expected_data = getattr(args, "expected_data_sha256", None)
    if expected_data is not None and data.sha256 != expected_data:
        raise ValueError(f"data SHA256 mismatch: expected {expected_data}, got {data.sha256}")
    origins = data.origins(args.horizon)
    receipt["data"] = dict(name=data.name, path=data.path, sha256=data.sha256,
                           columns=data.columns, windows=[len(part) for part in origins],
                           window_counts=dict(zip(("train", "validation", "test"), map(len, origins))),
                           origins_sha256={split: hashlib.sha256(part.astype("<i8").tobytes()).hexdigest()
                               for split, part in zip(("train", "validation", "test"), origins)})
    lr = 0.0001 if args.dataset == "cement" else 0.001
    config = dict(channels=len(data.columns), lookback=96, horizon=args.horizon,
                  levels=3, node_dim=40, width=32, top_k=6, layers=3, dropout=0.30)
    receipt["model"] = config
    receipt["training"] = dict(batch_size=32, initial_lr=lr, scheduler="type1", patience=3,
                               beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0,
                               epochs=args.epochs, max_steps=args.max_steps, seed=args.seed,
                               drop_last=False, checkpoint_history="all", selection="strict_validation_mse_decrease",
                               test_policy="once_after_training_from_best_checkpoint")
    write_json(destination / "scaler.json", dict(columns=data.columns, mean=data.mean.tolist(),
                                                  scale=data.scale.tolist(), train_rows=data.train_rows))
    write_json(destination / "resolved-config.json", dict(model=config, training=receipt["training"],
                                                          data=receipt["data"]))
    write_json(destination / "receipt.json", receipt)
    model = WaveForM(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    generator = torch.Generator().manual_seed(args.seed)
    best_loss, best_epoch, stale, steps = float("inf"), 0, 0, 0
    best_directory = None
    epochs = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_lr = lr * 0.5 ** max(epoch - 2, 0)
        for group in optimizer.param_groups:
            group["lr"] = epoch_lr
        order = torch.randperm(len(origins[0]), generator=generator).numpy()
        squared, elements, windows = 0.0, 0, 0
        synchronize(device)
        begin = time.perf_counter()
        bounded = False
        for start in range(0, len(order), 32):
            x, y = data.batch(origins[0][order[start:start + 32]], args.horizon)
            x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = (prediction - y).square().mean()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}, step {steps}")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all().item() for p in model.parameters()):
                raise FloatingPointError(f"missing/non-finite gradient at epoch {epoch}, step {steps}")
            optimizer.step()
            squared += (prediction.detach().double() - y.double()).square().sum().item()
            elements += y.numel()
            windows += y.shape[0]
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                bounded = True
                break
        synchronize(device)
        train_seconds = time.perf_counter() - begin
        entry = dict(epoch=epoch, lr=epoch_lr, train_mse=squared / elements, train_windows=windows,
                     train_elements=elements, train_seconds=train_seconds, steps=steps,
                     train_batches=(windows + 31) // 32, train_tail_batch_size=(windows - 1) % 32 + 1,
                     complete_training_epoch=not bounded)
        if not bounded:
            begin = time.perf_counter()
            validation = evaluate(model, data, origins[1], args.horizon, device)
            synchronize(device)
            entry.update(validation=validation, validation_seconds=time.perf_counter() - begin)
            if not np.isfinite(validation["mse"]):
                raise FloatingPointError("non-finite validation loss")
            if validation["mse"] < best_loss:
                best_loss, best_epoch, stale = validation["mse"], epoch, 0
            else:
                stale += 1
        # Store the learning rate that applies at the next epoch boundary.
        for group in optimizer.param_groups:
            group["lr"] = lr * 0.5 ** max(epoch - 1, 0)
        epochs.append(entry)
        checkpoint_begin = time.perf_counter()
        directory = checkpoint(destination, model, optimizer, epoch, best_epoch,
                               best_loss if np.isfinite(best_loss) else None, stale, generator,
                               histories=epochs, optimizer_steps=steps)
        if best_epoch == epoch:
            best_directory = directory
        receipt.setdefault("checkpoint_seconds_by_epoch", {})[str(epoch)] = time.perf_counter() - checkpoint_begin
        write_json(destination / "epochs.json", epochs)
        receipt.update(epochs_completed=epoch, optimizer_steps=steps, best_epoch=best_epoch,
                       best_validation_mse=best_loss if np.isfinite(best_loss) else None,
                       last_checkpoint=str(directory.relative_to(destination)), stale_epochs=stale)
        if best_directory is not None:
            receipt["best_checkpoint"] = str(best_directory.relative_to(destination))
        write_json(destination / "receipt.json", receipt)
        print(json.dumps(entry), flush=True)
        if bounded or stale >= 3:
            break
    receipt.update(optimizer_steps=steps, best_epoch=best_epoch, bounded=bool(args.max_steps),
                   stop_reason="bounded_steps" if args.max_steps else "patience" if stale >= 3 else "max_epochs")
    if best_directory is not None and not args.max_steps:
        model.load_named_parameters(load_file(best_directory / "model.safetensors", device=str(device)))
        begin = time.perf_counter()
        metrics = evaluate(model, data, origins[2], args.horizon, device, original_units=True)
        synchronize(device)
        if not np.isfinite(metrics["mse"]) or not np.isfinite(metrics["mae"]):
            raise FloatingPointError("non-finite test metrics")
        metrics.update(best_epoch=best_epoch, test_seconds=time.perf_counter() - begin,
                       scale="standardized", test_passes=1,
                       checkpoint=str(best_directory.relative_to(destination)))
        write_json(destination / "metrics.json", metrics)
        receipt["metrics"] = metrics


def fixture(args, destination, device, receipt):
    from waveform import WaveForM, haar_dwt, haar_idwt, prediction_lengths, reconstruct_forecast

    cases = [(2, 96, 15, 7), (1, 97, 15, 7), (1, 95, 30, 18),
             (3, 98, 60, 21), (1, 1, 1, 1)]
    reports = []
    for case, (batch, lookback, horizon, channels) in enumerate(cases):
        directory = destination / f"case-{case}"
        directory.mkdir()
        config = dict(channels=channels, lookback=lookback, horizon=horizon, levels=3,
                      node_dim=40, width=32, top_k=min(6, channels), layers=3, dropout=0.0)
        model = WaveForM(**config).to(device).eval()
        save_file({name: p.detach().cpu().contiguous() for name, p in model.named_parameters()},
                  directory / "model.safetensors")
        x = torch.randn(batch, lookback, channels, device=device, requires_grad=True)
        target = torch.randn(batch, horizon, channels, device=device)
        trace, timings = {}, {}
        prediction = model(x, trace=trace, timings=timings)
        loss = (prediction - target).square().mean()
        synchronize(device)
        begin = time.perf_counter()
        loss.backward()
        synchronize(device)
        timings["backward_seconds"] = time.perf_counter() - begin
        tensors = {"input": x, "target": target, **trace, "loss": loss.reshape(1),
                   "grad.input": x.grad, "grad.graph.raw": trace["graph.raw"].grad}
        for name, parameter in model.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
                raise AssertionError(f"missing/non-finite parameter gradient: {name}")
            tensors["grad.param." + name] = parameter.grad
        if not all(torch.isfinite(value).all().item() for value in tensors.values()):
            raise AssertionError("non-finite fixture tensor")
        mask, raw_grad = trace["graph.mask"], trace["graph.raw"].grad
        dropped = mask == 0
        dropped_max = raw_grad[dropped].abs().max().item() if dropped.any().item() else 0.0
        selected_positive = (mask > 0) & (trace["graph.raw"] > 0)
        selected_max = raw_grad[selected_positive].abs().max().item() if selected_positive.any().item() else 0.0
        if dropped_max != 0 or (channels > 1 and selected_max <= 0):
            raise AssertionError("top-k selected/dropped edge gradient check failed")
        save_file({name: value.detach().cpu().contiguous() for name, value in tensors.items()},
                  directory / "fixture.safetensors")
        # Independent explicit analysis matrices check analysis values and true
        # MSE derivatives; matrix construction uses only scalar linear algebra.
        matrix = np.eye(lookback, dtype=np.float64)
        detail_matrices = []
        for _ in range(3):
            length = matrix.shape[0]
            low, high = [], []
            for row in range(0, length, 2):
                left, right = matrix[row], matrix[min(row + 1, length - 1)]
                low.append((left + right) / np.sqrt(2))
                high.append((left - right) / np.sqrt(2))
            matrix = np.stack(low)
            detail_matrices.append(np.stack(high))
        matrices = [matrix, *detail_matrices]
        source = x.detach().transpose(1, 2).requires_grad_()
        bands = haar_dwt(source, 3)
        expected = [source.detach().double() @ torch.as_tensor(m.T, device=device) for m in matrices]
        for actual, reference in zip(bands, expected):
            torch.testing.assert_close(actual.double(), reference, atol=1e-5, rtol=1e-4)
        reconstructed = haar_idwt(bands, lookback)
        torch.testing.assert_close(reconstructed, source, atol=1e-5, rtol=1e-4)
        band_targets = [torch.randn_like(band) for band in bands]
        elements = sum(band.numel() for band in bands)
        analysis_loss = sum((band - truth).square().sum() for band, truth in zip(bands, band_targets)) / elements
        analysis_gradient = torch.autograd.grad(analysis_loss, source)[0]
        expected_gradient = sum((2 / elements) * (actual - truth.double()) @ torch.as_tensor(m, device=device)
                                for actual, truth, m in zip(expected, band_targets, matrices))
        torch.testing.assert_close(analysis_gradient.double(), expected_gradient, atol=1e-4, rtol=1e-3)
        # Each future coordinate must depend on predicted coefficients, even
        # when historic odd-length symmetric extension crosses the boundary.
        predicted = [torch.randn(batch, channels, length, device=device, requires_grad=True)
                     for length in prediction_lengths(lookback, horizon, 3)]
        forecast = reconstruct_forecast([band.detach() for band in bands], predicted, lookback, horizon)
        future_norms = []
        for index in range(horizon):
            gradients = torch.autograd.grad(forecast[..., index].sum(), predicted, retain_graph=True)
            norm = sum(gradient.square().sum().item() for gradient in gradients)
            if norm <= 0:
                raise AssertionError(f"future index {index} is fixed by the history")
            future_norms.append(norm)
        report = dict(case=case, batch=batch, config=config, timing=timings,
                      loss=loss.item(), selected_positive_edges=int(selected_positive.sum().item()),
                      selected_gradient_max=selected_max, dropped_gradient_max=dropped_max,
                      dropped_positive_edges=int(((mask == 0) & (trace["graph.raw"] > 0)).sum().item()),
                      future_gradient_norm_squared=future_norms,
                      haar_analysis_max_error=max((a.double() - b).abs().max().item() for a, b in zip(bands, expected)),
                      haar_gradient_max_error=(analysis_gradient.double() - expected_gradient).abs().max().item(),
                      tensor_shapes={name: list(value.shape) for name, value in tensors.items()},
                      tolerances=dict(forward_atol=1e-5, forward_rtol=1e-4, gradient_atol=1e-4, gradient_rtol=1e-3),
                      passed=True)
        write_json(directory / "fixture.json", report)
        reports.append(report)
        print(json.dumps({key: report[key] for key in ("case", "config", "loss", "timing", "passed")}), flush=True)
    receipt["cases"] = len(reports)
    write_json(destination / "fixture.json", dict(passed=True, cases=reports,
               parameters="model.safetensors: exact named parameter keys, affine [out,in], convolution [out,in,kernel]",
               values="fixture.safetensors: input/target/output/loss/grad.input/grad.graph.raw/grad.param.<name> plus traces"))


def sha256_argument(value):
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value.lower()):
        raise argparse.ArgumentTypeError("expected a 64-character SHA256 hex digest")
    return value.lower()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "fixture", "ett"):
        sub = subparsers.add_parser(name, allow_abbrev=False)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--device", default="cuda:0", choices=("cuda:0",) if name == "ett" else None,
                         required=name == "ett")
        sub.add_argument("--expected-gpu-uuid", required=name == "ett")
        sub.add_argument("--seed", type=int, choices=(2021, 2022, 2023), default=2021, required=name == "ett")
        if name == "smoke":
            sub.add_argument("--dataset", choices=("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "cement"), required=True)
            sub.add_argument("--horizon", type=int, required=True)
            sub.add_argument("--epochs", type=int, choices=(1, 2, 3), default=1)
            sub.add_argument("--max-steps", type=int)
        elif name == "ett":
            sub.add_argument("--dataset", choices=("ETTh1", "ETTh2", "ETTm1", "ETTm2"), required=True)
            sub.add_argument("--horizon", type=int, choices=(96, 192, 336, 720), required=True)
            sub.add_argument("--expected-data-sha256", type=sha256_argument, required=True)
            sub.set_defaults(epochs=100, max_steps=None)
    args = parser.parse_args(argv)
    if args.command == "smoke" and (args.horizon < 1 or (args.max_steps is not None and args.max_steps < 1)):
        parser.error("horizon and max-steps must be positive")
    if not args.output.resolve().is_relative_to((ROOT / "runs").resolve()):
        parser.error("output must be inside ignored runs/")
    return args


def main():
    args = parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    receipt = dict(format_version=1, purpose="formal_ett" if args.command == "ett" else "development_only",
                   status="running", command=sys.argv,
                   seed=args.seed, source_hashes={name: digest(Path(__file__).parent / name)
                        for name in ("waveform.py", "waveform_data.py", "run_waveform.py", "uv.lock", "pyproject.toml")},
                   expected_data_sha256=getattr(args, "expected_data_sha256", None),
                   expected_gpu_uuid=args.expected_gpu_uuid,
                   git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    write_json(destination / "receipt.json", receipt)
    begin = time.perf_counter()
    device = None
    try:
        if args.command == "ett":
            from waveform_data import PUBLIC
            actual = digest(ROOT / PUBLIC[args.dataset])
            if actual != args.expected_data_sha256:
                raise ValueError(f"data SHA256 mismatch: expected {args.expected_data_sha256}, got {actual}")
        device, receipt["environment"] = setup(args)
        write_json(destination / "receipt.json", receipt)
        if args.command in ("smoke", "ett"):
            smoke(args, destination, device, receipt)
        else:
            fixture(args, destination, device, receipt)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        (destination / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        receipt["elapsed_seconds"] = time.perf_counter() - begin
        if device is not None:
            receipt["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            receipt["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        receipt["artifacts"] = {str(path.relative_to(destination)): dict(bytes=path.stat().st_size, sha256=digest(path))
                                for path in destination.rglob("*") if path.is_file() and path.name != "receipt.json"}
        receipt["artifact_bytes"] = sum(item["bytes"] for item in receipt["artifacts"].values())
        write_json(destination / "receipt.json", receipt)


if __name__ == "__main__":
    main()
