"""Formal Weather reference with frozen Rust initialization, orders and dropout bits.

This runner does not resume. Checkpoint torch/shuffle RNG fields are diagnostic
placeholders; the retained paired random-input files describe the actual stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

from run_waveform import checkpoint, evaluate, setup, sha256_argument, synchronize, write_json
from waveform import WaveForM
from waveform_data import PUBLIC, ROOT, digest, load_dataset

BATCH = 32
BANDS = (12, 48, 24, 12)
CHANNELS = 21


def mask_bytes(windows):
    return sum((min(BATCH, windows - start) * CHANNELS * length + 7) // 8
               for start in range(0, windows, BATCH) for length in BANDS)


class DropoutReplay:
    """Consume every batch/site exactly once, including independently packed tails."""

    def __init__(self, path, windows, epoch):
        self.packed = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        if windows < 1 or epoch < 1 or len(self.packed) != mask_bytes(windows):
            raise ValueError("dropout schedule length or epoch differs")
        self.windows, self.batches = windows, (windows + BATCH - 1) // BATCH
        self.offset, self.band, self.batch = 0, 0, 0
        self.first_forward_id = (epoch - 1) * self.batches
        self.next_forward_id = self.first_forward_id

    def apply(self, x, probability, training):
        batch_size = min(BATCH, self.windows - self.batch * BATCH)
        if (not training or probability != 0.30 or self.batch >= self.batches
                or tuple(x.shape) != (batch_size, CHANNELS, BANDS[self.band])):
            raise ValueError("unexpected WaveForM dropout site or tail batch")
        size = (x.numel() + 7) // 8
        if self.offset + size > len(self.packed):
            raise ValueError("truncated dropout schedule")
        packed = self.packed[self.offset:self.offset + size]
        mask = np.unpackbits(packed, bitorder="little", count=x.numel()).reshape(tuple(x.shape))
        # Unused tail bits must be zero, as emitted by the frozen Rust exporter.
        remainder = x.numel() % 8
        if remainder and int(packed[-1]) >> remainder:
            raise ValueError("nonzero dropout padding bits")
        self.offset += size
        self.band = (self.band + 1) % len(BANDS)
        if self.band == 0:
            self.batch += 1
            self.next_forward_id += 1
        return x * torch.from_numpy(mask).to(x.device) * (1.0 / (1.0 - probability))

    def finish(self):
        if (self.offset != len(self.packed) or self.band != 0 or self.batch != self.batches
                or self.next_forward_id != self.first_forward_id + self.batches):
            raise ValueError("dropout schedule was not fully consumed")


def load_plan(args, directory):
    if digest(args.rng_plan) != args.expected_rng_plan_sha256:
        raise ValueError("paired RNG plan SHA256 differs")
    plan = json.loads(args.rng_plan.read_text(encoding="utf-8"))
    if (plan["format_version"] != 1 or plan["dataset"] != args.dataset
            or plan["horizon"] != args.horizon or plan["seed"] != args.seed
            or type(plan["train_windows"]) is not int or plan["train_windows"] < 1):
        raise ValueError("paired RNG plan case differs")
    identity = plan["identity"]
    if (identity["protocol"] != "custom-lsf-v1-weather-paired-rng-v1"
            or identity["data_sha256"] != args.expected_data_sha256
            or digest(args.exporter) != identity["exporter_sha256"]):
        raise ValueError("paired RNG exporter/data/protocol identity differs")
    if set(plan["epoch_orders"]) != {str(epoch) for epoch in range(1, 101)}:
        raise ValueError("paired RNG plan must freeze all 100 epoch orders")
    for value in [identity[key] for key in ("exporter_sha256", "data_sha256", "config_sha256", "source_sha256")]:
        sha256_argument(value)
    for value in [*plan["epoch_orders"].values(), *plan["first_epoch"].values()]:
        sha256_argument(value)
    if plan["first_epoch"]["order_sha256"] != plan["epoch_orders"]["1"]:
        raise ValueError("first epoch order anchors disagree")
    rng = directory / "rng"
    rng.mkdir(exist_ok=False)
    for label, filename in (("initial", "initial.safetensors"), ("post_init", "post-init.json")):
        source = Path(plan[label]["path"])
        if not source.is_absolute() or digest(source) != plan[label]["sha256"]:
            raise ValueError(f"paired {label} identity differs")
        shutil.copyfile(source, rng / filename)
        if digest(rng / filename) != plan[label]["sha256"]:
            raise ValueError(f"copied paired {label} identity differs")
    shutil.copyfile(args.rng_plan, directory / "rng-plan.json")
    if digest(directory / "rng-plan.json") != args.expected_rng_plan_sha256:
        raise ValueError("copied RNG plan identity differs")
    return plan


def export_epoch(args, directory, plan, epoch):
    rng = directory / "rng"
    order_path, masks_path = rng / f"order-{epoch}.bin", rng / f"masks-{epoch}.bin"
    if order_path.exists() or masks_path.exists():
        raise FileExistsError("paired epoch random inputs already exist")
    command = [str(args.exporter), "epoch", str(rng), str(args.horizon),
               str(plan["train_windows"]), str(args.seed), str(epoch)]
    begin = time.perf_counter()
    with (rng / f"export-{epoch}.log").open("x", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True, check=False)
        log.write(result.stdout)
    if result.returncode:
        raise RuntimeError(f"RNG exporter failed at epoch {epoch}, exit={result.returncode}")
    windows = plan["train_windows"]
    if order_path.stat().st_size != windows * 8 or masks_path.stat().st_size != mask_bytes(windows):
        raise ValueError(f"epoch {epoch}: random input byte count differs")
    order = np.fromfile(order_path, dtype="<u8")
    if not np.array_equal(np.sort(order), np.arange(windows, dtype=np.uint64)):
        raise ValueError(f"epoch {epoch}: order is not a complete permutation")
    hashes = dict(order_sha256=digest(order_path), masks_sha256=digest(masks_path))
    if hashes["order_sha256"] != plan["epoch_orders"][str(epoch)]:
        raise ValueError(f"epoch {epoch}: frozen order SHA256 differs")
    if epoch == 1 and hashes != plan["first_epoch"]:
        raise ValueError("first epoch order/mask anchors differ")
    metadata = json.loads(result.stdout)
    expected = dict(epoch=epoch, horizon=args.horizon, seed=args.seed, train_windows=windows,
                    next_forward_id=epoch * ((windows + BATCH - 1) // BATCH),
                    masks_bytes=mask_bytes(windows), **hashes)
    if metadata != expected:
        raise ValueError(f"epoch {epoch}: exporter metadata differs from emitted files")
    write_json(rng / f"export-{epoch}.json", metadata)
    return order, masks_path, dict(hashes, rng_export_seconds=time.perf_counter() - begin)


def train(args, directory, receipt, plan, device):
    data = load_dataset(args.dataset)
    origins = data.origins(args.horizon)
    if (data.sha256 != args.expected_data_sha256 or len(data.columns) != CHANNELS
            or len(origins[0]) != plan["train_windows"]):
        raise ValueError("paired Weather data identity/columns/windows differ")
    receipt["data"] = dict(name=data.name, path=data.path, sha256=data.sha256, columns=data.columns,
                           windows=[len(part) for part in origins],
                           window_counts=dict(zip(("train", "validation", "test"), map(len, origins))),
                           origins_sha256={split: hashlib.sha256(part.astype("<i8").tobytes()).hexdigest()
                               for split, part in zip(("train", "validation", "test"), origins)})
    config = dict(channels=len(data.columns), lookback=96, horizon=args.horizon, levels=3,
                  node_dim=40, width=32, top_k=6, layers=3, dropout=0.30)
    training = dict(batch_size=32, initial_lr=0.001, scheduler="type1", patience=3,
                    beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0, epochs=100,
                    max_steps=None, seed=args.seed, drop_last=False, checkpoint_history="all",
                    selection="strict_validation_mse_decrease", test_policy="once_after_training_from_best_checkpoint")
    receipt.update(model=config, training=training)
    write_json(directory / "scaler.json", dict(columns=data.columns, mean=data.mean.tolist(),
                                               scale=data.scale.tolist(), train_rows=data.train_rows))
    write_json(directory / "resolved-config.json", dict(model=config, training=training, data=receipt["data"]))
    write_json(directory / "receipt.json", receipt)
    model = WaveForM(**config).to(device)
    model.load_named_parameters(load_file(directory / "rng/initial.safetensors", device=str(device)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    checkpoint_generator = torch.Generator().manual_seed(args.seed)  # Unused placeholder; not a resume contract.
    parameters = list(model.parameters())
    best_loss, best_epoch, stale, forward = math.inf, 0, 0, 0
    history = []
    for epoch in range(1, 101):
        order, masks_path, random_evidence = export_epoch(args, directory, plan, epoch)
        replay = DropoutReplay(masks_path, len(order), epoch)
        if replay.first_forward_id != forward:
            raise ValueError("paired forward stream counter differs")
        model.train()
        lr = 0.001 * 0.5 ** max(epoch - 2, 0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        squared, windows, elements = 0.0, 0, 0
        synchronize(device)
        begin = time.perf_counter()
        with patch("waveform.F.dropout", replay.apply):
            for start in range(0, len(order), BATCH):
                x, y = data.batch(origins[0][order[start:start + BATCH]], args.horizon)
                x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
                optimizer.zero_grad(set_to_none=True)
                before_offset = replay.offset
                prediction = model(x)
                expected_bytes = sum((x.shape[0] * CHANNELS * length + 7) // 8 for length in BANDS)
                if replay.band or replay.offset - before_offset != expected_bytes or replay.next_forward_id != forward + 1:
                    raise ValueError("paired batch dropout coverage differs")
                loss = (prediction - y).square().mean()
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"non-finite training loss at epoch {epoch}, update {forward}")
                loss.backward()
                if any(p.grad is None for p in parameters) or not torch.stack(
                        [torch.isfinite(p.grad).all() for p in parameters]).all().item():
                    raise FloatingPointError(f"invalid gradient at epoch {epoch}, update {forward}")
                optimizer.step()
                squared += (prediction.detach().double() - y.double()).square().sum().item()
                windows += x.shape[0]
                elements += y.numel()
                forward += 1
        replay.finish()
        if windows != len(origins[0]) or elements != windows * args.horizon * len(data.columns) or forward != replay.next_forward_id:
            raise ValueError("paired training epoch coverage differs")
        synchronize(device)
        train_seconds = time.perf_counter() - begin
        begin = time.perf_counter()
        validation = evaluate(model, data, origins[1], args.horizon, device)
        synchronize(device)
        validation_seconds = time.perf_counter() - begin
        if not math.isfinite(validation["mse"]) or validation["windows"] != len(origins[1]):
            raise ValueError("validation coverage or loss differs")
        if validation["mse"] < best_loss:
            best_loss, best_epoch, stale = validation["mse"], epoch, 0
        else:
            stale += 1
        row = dict(epoch=epoch, lr=lr, train_mse=squared / elements, train_windows=windows,
                   train_elements=elements, train_seconds=train_seconds, steps=forward,
                   train_batches=(windows + 31) // 32, train_tail_batch_size=(windows - 1) % 32 + 1,
                   complete_training_epoch=True, validation=validation, validation_seconds=validation_seconds,
                   first_forward_id=replay.first_forward_id, next_forward_id=forward,
                   masks_bytes=replay.offset, **random_evidence)
        history.append(row)
        for group in optimizer.param_groups:
            group["lr"] = 0.001 * 0.5 ** max(epoch - 1, 0)
        begin = time.perf_counter()
        checkpoint(directory, model, optimizer, epoch, best_epoch, best_loss, stale, checkpoint_generator,
                   histories=history, optimizer_steps=forward)
        receipt.setdefault("checkpoint_seconds_by_epoch", {})[str(epoch)] = time.perf_counter() - begin
        write_json(directory / "epochs.json", history)
        receipt.update(epochs_completed=epoch, optimizer_steps=forward, best_epoch=best_epoch,
                       best_validation_mse=best_loss, stale_epochs=stale,
                       best_checkpoint=f"checkpoints/epoch-{best_epoch:03}", last_checkpoint=f"checkpoints/epoch-{epoch:03}")
        write_json(directory / "receipt.json", receipt)
        print(json.dumps(row), flush=True)
        if stale == 3:
            break
    if digest(args.exporter) != plan["identity"]["exporter_sha256"]:
        raise ValueError("RNG exporter identity changed during training")
    best = directory / receipt["best_checkpoint"]
    model.load_named_parameters(load_file(best / "model.safetensors", device=str(device)))
    begin = time.perf_counter()
    metrics = evaluate(model, data, origins[2], args.horizon, device, original_units=True)
    synchronize(device)
    if (metrics["windows"] != len(origins[2]) or metrics["elements"] != len(origins[2]) * args.horizon * len(data.columns)
            or not all(math.isfinite(metrics[key]) for key in ("mse", "mae"))):
        raise ValueError("test coverage or value differs")
    metrics.update(best_epoch=best_epoch, test_seconds=time.perf_counter() - begin,
                   scale="standardized", test_passes=1, checkpoint=receipt["best_checkpoint"])
    write_json(directory / "metrics.json", metrics)
    receipt.update(metrics=metrics, test_passes=1, bounded=False,
                   stop_reason="patience" if stale == 3 else "max_epochs")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", choices=("Weather",), required=True)
    parser.add_argument("--horizon", type=int, choices=(96, 192, 336, 720), required=True)
    parser.add_argument("--seed", type=int, choices=(2021, 2022, 2023), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0",), required=True)
    parser.add_argument("--expected-gpu-uuid", required=True)
    parser.add_argument("--expected-data-sha256", type=sha256_argument, required=True)
    parser.add_argument("--rng-plan", type=Path, required=True)
    parser.add_argument("--expected-rng-plan-sha256", type=sha256_argument, required=True)
    parser.add_argument("--exporter", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.output.resolve().is_relative_to((ROOT / "runs").resolve()):
        parser.error("output must be inside ignored runs/")
    args.output, args.rng_plan, args.exporter = (path.resolve() for path in (args.output, args.rng_plan, args.exporter))
    return args


def main():
    args = parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    receipt = dict(format_version=1, purpose="formal_weather", status="running", command=sys.argv,
                   seed=args.seed, expected_data_sha256=args.expected_data_sha256,
                   expected_gpu_uuid=args.expected_gpu_uuid, test_passes=0,
                   paired_rng_plan_sha256=args.expected_rng_plan_sha256, paired_rng_plan_path=str(args.rng_plan),
                   source_hashes={name: digest(Path(__file__).parent / name) for name in
                       ("waveform.py", "waveform_data.py", "run_waveform.py", "run_waveform_weather_paired.py", "uv.lock", "pyproject.toml")},
                   git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    write_json(directory / "receipt.json", receipt)
    begin, device = time.perf_counter(), None
    try:
        if digest(ROOT / PUBLIC[args.dataset]) != args.expected_data_sha256:
            raise ValueError("Weather data SHA256 mismatch")
        plan = load_plan(args, directory)
        receipt["paired_rng"] = dict(identity=plan["identity"], initial_sha256=plan["initial"]["sha256"],
                                     post_init_sha256=plan["post_init"]["sha256"], exporter_path=str(args.exporter),
                                     exporter_sha256=plan["identity"]["exporter_sha256"], resume_supported=False,
                                     checkpoint_shuffle_rng="placeholder_not_used")
        device, receipt["environment"] = setup(args)
        write_json(directory / "receipt.json", receipt)
        train(args, directory, receipt, plan, device)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        (directory / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        receipt["elapsed_seconds"] = time.perf_counter() - begin
        if device is not None:
            receipt["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            receipt["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        receipt["artifacts"] = {str(path.relative_to(directory)): dict(bytes=path.stat().st_size, sha256=digest(path))
                                for path in directory.rglob("*") if path.is_file() and path.name != "receipt.json"}
        receipt["artifact_bytes"] = sum(item["bytes"] for item in receipt["artifacts"].values())
        write_json(directory / "receipt.json", receipt)


if __name__ == "__main__":
    main()
