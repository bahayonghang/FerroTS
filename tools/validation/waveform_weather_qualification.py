"""One real C21 Weather tail batch, with frozen initialization and dropout inputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from run_waveform import setup, write_json
from run_waveform_weather_paired import BANDS, BATCH, CHANNELS, DropoutReplay
from waveform import WaveForM
from waveform_data import digest, load_dataset


def prepare(directory: Path, plan_path: Path) -> None:
    plan_path = plan_path.resolve()
    plan = json.loads(plan_path.read_text())
    horizon, seed, windows = (plan[key] for key in ("horizon", "seed", "train_windows"))
    if plan["dataset"] != "Weather" or seed != 2021 or horizon not in (96, 336):
        raise ValueError("qualification requires Weather H96/H336 seed2021")
    initial = Path(plan["initial"]["path"])
    order_path, masks_path = (plan_path.parent / name for name in ("order-1.bin", "masks-1.bin"))
    for path, expected in ((initial, plan["initial"]["sha256"]),
                           (order_path, plan["first_epoch"]["order_sha256"]),
                           (masks_path, plan["first_epoch"]["masks_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"frozen input SHA256 differs: {path}")
    if not initial.is_absolute():
        raise ValueError("initial weights path must be absolute")
    order = np.fromfile(order_path, dtype="<u8")
    if len(order) != windows or not np.array_equal(np.sort(order), np.arange(windows)):
        raise ValueError("first order must be a complete training permutation")
    data = load_dataset("Weather")
    origins = data.origins(horizon)[0]
    if len(origins) != windows or len(data.columns) != CHANNELS or data.sha256 != plan["identity"]["data_sha256"]:
        raise ValueError("Weather data fingerprint/channels/train windows differ")
    batches = (windows + BATCH - 1) // BATCH
    tail = (windows - 1) % BATCH + 1
    if tail != {96: 24, 336: 8}[horizon]:
        raise ValueError("unexpected Weather qualification tail")
    selected_origins = origins[order[(batches - 1) * BATCH:]]
    x_array, target_array = data.batch(selected_origins, horizon)
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(initial, directory / "model.safetensors")
    visible_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible_uuid.startswith("GPU-") or "," in visible_uuid:
        raise ValueError("qualification requires one physical CUDA_VISIBLE_DEVICES GPU UUID")
    device, environment = setup(SimpleNamespace(device="cuda:0", seed=seed, expected_gpu_uuid=visible_uuid))
    config = dict(channels=21, lookback=96, horizon=horizon, levels=3,
                  node_dim=40, width=32, top_k=6, layers=3, dropout=0.30)
    metadata = dict(config=config, seed=seed, forward_id=batches - 1, batch_size=tail,
                    formal_batch_size=BATCH, train_windows=windows, plan=str(plan_path),
                    plan_sha256=digest(plan_path), initial_sha256=digest(initial),
                    data_sha256=data.sha256, columns=data.columns,
                    origins=selected_origins.tolist(), first_epoch=plan["first_epoch"],
                    tolerances=dict(forward_atol=1e-5, forward_rtol=1e-4,
                                    gradient_atol=1e-4, gradient_rtol=1e-3))
    write_json(directory / "fixture.json", metadata)
    replay = DropoutReplay(masks_path, windows, 1)
    replay.batch = batches - 1
    replay.next_forward_id = batches - 1
    replay.offset = (batches - 1) * sum((BATCH * CHANNELS * length + 7) // 8 for length in BANDS)
    masks, band_offsets = {}, []

    def replay_tail(x, probability, training):
        band = replay.band
        start = replay.offset
        result = replay.apply(x, probability, training)
        band_offsets.append(dict(band=band, start_byte=start, end_byte=replay.offset,
                                 elements=x.numel()))
        bits = np.unpackbits(replay.packed[start:replay.offset], bitorder="little", count=x.numel())
        masks[f"mask.{band}"] = torch.from_numpy(bits.copy()).reshape(x.shape).float()
        return result

    model = WaveForM(**config).to(device).train()
    model.load_named_parameters(load_file(directory / "model.safetensors", device=str(device)))
    x = torch.from_numpy(x_array).to(device).requires_grad_()
    target = torch.from_numpy(target_array).to(device)
    trace = {}
    torch.cuda.synchronize()
    begin = time.perf_counter()
    with patch("waveform.F.dropout", replay_tail):
        output = model(x, trace=trace)
    replay.finish()
    metadata["dropout_band_offsets"] = band_offsets
    write_json(directory / "fixture.json", metadata)
    trace["graph.selected"].retain_grad()
    loss = (output - target).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    raw, mask = trace["graph.raw"], trace["graph.mask"]
    gradient = raw.grad
    dropped_positive = (mask == 0) & (raw > 0)
    selected_positive = (mask > 0) & (raw > 0)
    dropped_nonzero = int((gradient[mask == 0] != 0).sum().item())
    selected_nonzero = int((gradient[selected_positive] != 0).sum().item())
    graph_evidence = dict(dropped_positive_edges=int(dropped_positive.sum().item()),
                          dropped_nonzero_gradients=dropped_nonzero,
                          selected_positive_edges=int(selected_positive.sum().item()),
                          selected_positive_nonzero_gradients=selected_nonzero)
    if (graph_evidence["dropped_positive_edges"] == 0 or dropped_nonzero != 0
            or selected_nonzero == 0 or selected_nonzero != graph_evidence["selected_positive_edges"]):
        raise AssertionError(f"C21 real MSE graph-gradient qualification failed: {graph_evidence}")
    tensors = dict(input=x, target=target, output=output, loss=loss.reshape(1), **masks)
    tensors.update({name: value for name, value in trace.items()
                    if name.startswith("graph.") or name.endswith(".prediction")})
    tensors.update({"grad.input": x.grad, "grad.graph.raw": gradient,
                    "grad.graph.selected": trace["graph.selected"].grad})
    tensors.update({f"grad.param.{name}": parameter.grad for name, parameter in model.named_parameters()})
    if any(value is None or not torch.isfinite(value).all().item() for value in tensors.values()):
        raise AssertionError("missing or nonfinite model/graph gradient or prediction")
    save_file({name: value.detach().cpu().contiguous() for name, value in tensors.items()},
              directory / "fixture.safetensors")
    write_json(directory / "python-receipt.json", dict(
        passed=True, scope="one actual first-epoch tail batch; no optimizer update or formal training",
        environment=environment, fixture=metadata, graph=graph_evidence,
        forward_backward_seconds=seconds, loss=float(loss.detach()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        tensors_sha256=digest(directory / "fixture.safetensors")))
    print(json.dumps(dict(passed=True, directory=str(directory), graph=graph_evidence)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare"])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    prepare(args.output_dir, args.plan)
