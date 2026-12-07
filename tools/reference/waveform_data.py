"""Independent project-protocol data preparation for the WaveForM reference."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = {name: f"data/ETT-small/{name}.csv" for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")}
PUBLIC["Weather"] = "data/weather/weather.csv"
CEMENT = "data/阳泉回转窑联合训练孪生样本/data_in.csv"
SPLITS = ("train", "validation", "test")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    delta = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(delta == 1).tolist(), np.flatnonzero(delta == -1).tolist()))


@dataclass
class ProtocolData:
    name: str
    path: str
    sha256: str
    columns: list[str]
    values: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    train_rows: int
    spans: list[tuple[int, int, int]]
    target_bounds: list[tuple[int, int]]
    metadata: dict

    def origins(self, horizon: int, lookback: int = 96) -> list[np.ndarray]:
        """Global forecast origins, preserving full split/segment coverage."""
        result = []
        for split, (target_start, target_end) in enumerate(self.target_bounds):
            chunks = [np.arange(max(start + lookback, target_start), min(end, target_end) - horizon + 1, dtype=np.int64)
                      for start, end, owner in self.spans if owner == split]
            result.append(np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64))
        return result

    def batch(self, origins: np.ndarray, horizon: int, lookback: int = 96) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous FP32 [B,L,C] history and [B,H,C] targets."""
        x = self.values[origins[:, None] + np.arange(-lookback, 0)]
        y = self.values[origins[:, None] + np.arange(horizon)]
        return np.ascontiguousarray(x), np.ascontiguousarray(y)


def load_dataset(name: str) -> ProtocolData:
    """Load local immutable data using the project protocols, without downloads."""
    path = PUBLIC.get(name, CEMENT if name == "cement" else None)
    if path is None:
        raise ValueError(f"unsupported dataset {name}")
    source = ROOT / path
    frame = pd.read_csv(source)
    columns = frame.columns[1:].tolist()
    raw_rows = len(frame)
    if name == "cement":
        values, spans, bounds, training, metadata = prepare_cement(frame)
    else:
        values = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("public protocol requires complete finite values")
        if name.startswith("ETT"):
            factor = 4 if name.startswith("ETTm") else 1
            train, validation, end = np.array([8640, 11520, 14400]) * factor
        else:
            train = int(raw_rows * 0.7)
            end = raw_rows
            validation = end - int(raw_rows * 0.2)
        train, validation, end = int(train), int(validation), int(end)
        values = values[:end]
        bounds = [(0, train), (train, validation), (validation, end)]
        spans = [(0, train, 0), (0, validation, 1), (0, end, 2)]
        training = values[:train]
        metadata = {"row_boundaries": [0, train, validation, end], "raw_rows": raw_rows}
    mean = training.mean(axis=0)
    scale = training.std(axis=0, ddof=0)
    scale[scale == 0] = 1
    standardized = ((values - mean) / scale).astype(np.float32)
    return ProtocolData(name, path, digest(source), columns, standardized, mean, scale,
                        len(training), spans, bounds, metadata)


def prepare_cement(frame: pd.DataFrame):
    """Independent pandas implementation of cement-twin-v1 aggregation and spans."""
    columns = frame.columns[1:].tolist()
    timestamps = pd.to_datetime(frame.iloc[:, 0], format="%Y-%m-%dT%H:%M:%S.%f")
    frame = frame.iloc[:, 1:].astype(np.float64)
    frame.index = timestamps
    frame = frame.sort_index(kind="stable")
    frame = frame.loc[~frame.index.duplicated(keep="first")]
    resampler = frame.resample("1min")
    minute = resampler.mean().where(resampler.count() >= 3)
    values = minute.to_numpy()
    fuel = values[:, columns.index("窑头煤反馈")]
    state = np.where(np.isnan(fuel), -1, (fuel > 5).astype(np.int8))
    segments = []
    for start, end in runs(state != 0):
        active = None
        last = None
        missing = 0
        for row in range(start, end):
            if state[row] == 1:
                if active is None:
                    active = row
                last, missing = row, 0
            else:
                missing += 1
                if missing > 5 and active is not None:
                    segments.append((active, last + 1))
                    active = None
        if active is not None:
            segments.append((active, last + 1))
    segments = [(a, b) for a, b in segments if b - a >= 30]
    lengths = np.array([b - a for a, b in segments])
    midpoint = np.cumsum(lengths) - lengths / 2
    owners = np.searchsorted([lengths.sum() * 0.7, lengths.sum() * 0.8], midpoint, side="right")
    filled = np.full_like(values, np.nan)
    spans = []
    for (start, end), split in zip(segments, owners):
        filled[start:end] = pd.DataFrame(values[start:end]).ffill(limit=10).to_numpy()
        for a, b in runs(np.isfinite(filled[start:end]).all(axis=1)):
            spans.append((a + start, b + start, int(split)))
    training = np.concatenate([filled[a:b] for a, b, split in spans if split == 0])
    bounds = [(min(a for (a, b), s in zip(segments, owners) if s == split),
               max(b for (a, b), s in zip(segments, owners) if s == split)) for split in range(3)]
    metadata = {"grid_rows": len(values), "running_segments": len(segments),
                "segment_rows": int(lengths.sum()), "segments": [list(pair) + [int(s)] for pair, s in zip(segments, owners)],
                "usable_rows": [sum(b-a for a,b,s in spans if s == split) for split in range(3)],
                "split_segments": [int(np.count_nonzero(owners == split)) for split in range(3)]}
    return filled, spans, bounds, training, metadata
