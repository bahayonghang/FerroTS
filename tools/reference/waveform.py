"""Paper-derived WaveForM reference; no author implementation is imported.

Haar tensors have layout [batch, channel, time]. Bands are [A_J,D_1,...,D_J].
"""
from __future__ import annotations

import math
import time

import torch
from torch import nn
from torch.nn import functional as F


def band_lengths(length: int, levels: int) -> list[int]:
    if length < 1 or levels < 1:
        raise ValueError("length and levels must be positive")
    details = [(length + 2**j - 1) // 2**j for j in range(1, levels + 1)]
    return [details[-1], *details]


def haar_dwt(x: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Differentiable Haar analysis with repeated-edge symmetric extension."""
    if x.ndim != 3 or x.shape[-1] < 1 or levels < 1:
        raise ValueError("expected nonempty [B,C,T] and positive levels")
    details = []
    low = x
    for _ in range(levels):
        if low.shape[-1] % 2:
            low = torch.cat((low, low[..., -1:]), dim=-1)
        even, odd = low[..., ::2], low[..., 1::2]
        low = (even + odd) / math.sqrt(2)
        details.append((even - odd) / math.sqrt(2))
    return [low, *details]


def haar_idwt(bands: list[torch.Tensor], length: int) -> torch.Tensor:
    """Differentiable synthesis, cropping each level to its original length."""
    levels = len(bands) - 1
    expected = band_lengths(length, levels)
    if any(t.ndim != 3 or t.shape[-1] != size for t, size in zip(bands, expected)):
        raise ValueError("band shapes do not match requested synthesis length")
    low = bands[0]
    for j in range(levels, 0, -1):
        detail = bands[j]
        if low.shape != detail.shape:
            raise ValueError("approximation/detail shapes differ")
        even = (low + detail) / math.sqrt(2)
        odd = (low - detail) / math.sqrt(2)
        parent_length = (length + 2 ** (j - 1) - 1) // 2 ** (j - 1)
        low = torch.stack((even, odd), dim=-1).flatten(-2)[..., :parent_length]
    return low


def prediction_lengths(lookback: int, horizon: int, levels: int) -> list[int]:
    scales = [levels, *range(1, levels + 1)]
    totals = band_lengths(lookback + horizon, levels)
    return [total - lookback // 2**j for total, j in zip(totals, scales)]


def reconstruct_forecast(history: list[torch.Tensor], predicted: list[torch.Tensor],
                         lookback: int, horizon: int) -> torch.Tensor:
    """Replace boundary-crossing coefficients so every future point is learnable."""
    levels = len(history) - 1
    if len(predicted) != len(history):
        raise ValueError("history/prediction band counts differ")
    scales = [levels, *range(1, levels + 1)]
    complete = [torch.cat((past[..., :lookback // 2**j], future), dim=-1)
                for past, future, j in zip(history, predicted, scales)]
    return haar_idwt(complete, lookback + horizon)[..., lookback:]


class WaveForM(nn.Module):
    """Independent paper-derived model using the explicit project GP convention.

    Affine weights are [out,in]; convolution weights are [out,in,kernel].
    Public forward uses [B,L,C] history and returns [B,H,C].
    """

    def __init__(self, channels: int, lookback: int, horizon: int, levels: int = 3,
                 node_dim: int = 40, width: int = 32, top_k: int = 6,
                 layers: int = 3, dropout: float = 0.30):
        super().__init__()
        if min(channels, lookback, horizon, levels, node_dim, top_k, layers) < 1:
            raise ValueError("model dimensions must be positive")
        if width < 4 or width % 4 or not 0 <= dropout < 1 or top_k > channels:
            raise ValueError("width must be a positive multiple of four and dropout in [0,1)")
        self.channels, self.lookback, self.horizon = channels, lookback, horizon
        self.levels, self.layers, self.width = levels, layers, width
        self.top_k, self.dropout = top_k, dropout
        self._weights = nn.ParameterDict()
        self._names = []
        bound = math.sqrt(3) * 0.1
        self._add("node.source", torch.empty(channels, node_dim).uniform_(-bound, bound))
        self._add("node.target", torch.empty(channels, node_dim).uniform_(-bound, bound))
        for band, (history, future) in enumerate(zip(band_lengths(lookback, levels),
                                                    prediction_lengths(lookback, horizon, levels))):
            prefix = f"band.{band}"
            self._affine(prefix + ".input", 1, width)
            self._affine(prefix + ".skip0", history, width)
            for layer in range(layers):
                name = f"{prefix}.layer.{layer}"
                for kernel in (2, 3, 6, 7):
                    self._affine(f"{name}.conv.{kernel}", width, width // 4, kernel)
                for direction in ("plus", "minus"):
                    for hop in range(3):
                        self._affine(f"{name}.{direction}.{hop}", width, width)
                self._affine(name + ".skip", width, width)
                self._affine(name + ".res", width, width)
            self._affine(prefix + ".reduce", width, 1)
            self._affine(prefix + ".head", history, future)

    def _add(self, name, value):
        self._names.append(name)
        self._weights[name.replace(".", "__")] = nn.Parameter(value)

    def _affine(self, name, incoming, outgoing, kernel=None):
        shape = (outgoing, incoming) if kernel is None else (outgoing, incoming, kernel)
        bound = 1 / math.sqrt(incoming * (kernel or 1))
        self._add(name + ".weight", torch.empty(shape).uniform_(-bound, bound))
        self._add(name + ".bias", torch.empty(outgoing).uniform_(-bound, bound))

    def weight(self, name):
        return self._weights[name.replace(".", "__")]

    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        for name in self._names:
            yield (prefix + "." if prefix else "") + name, self.weight(name)

    @torch.no_grad()
    def load_named_parameters(self, parameters):
        expected = dict(self.named_parameters())
        if set(parameters) != set(expected):
            raise ValueError("parameter name set mismatch")
        if any(parameters[name].shape != value.shape or parameters[name].dtype != value.dtype
               for name, value in expected.items()):
            raise ValueError("parameter shape/dtype mismatch")
        for name, value in expected.items():
            value.copy_(parameters[name])

    def linear(self, x, name):
        return F.linear(x, self.weight(name + ".weight"), self.weight(name + ".bias"))

    def graph(self, trace=None):
        source, target = self.weight("node.source"), self.weight("node.target")
        raw = torch.relu(torch.tanh(3 * (source @ target.T - target @ source.T)))
        indices = torch.argsort(raw.detach(), dim=1, descending=True, stable=True)[:, :self.top_k]
        mask = torch.zeros_like(raw).scatter_(1, indices, 1)
        selected = raw * mask
        with_self = selected + torch.eye(self.channels, device=raw.device, dtype=raw.dtype)
        normalized = with_self / with_self.sum(dim=1, keepdim=True)
        if trace is not None:
            if raw.requires_grad:
                raw.retain_grad()
            trace.update({"graph.raw": raw, "graph.mask": mask,
                          "graph.selected": selected, "graph.normalized": normalized})
        return normalized

    def mixhop(self, z, adjacency, prefix):
        history = z
        result = self.linear(history, prefix + ".0")
        for hop in (1, 2):
            history = 0.05 * z + 0.95 * torch.einsum("bctd,cn->bntd", history, adjacency)
            result = result + self.linear(history, prefix + f".{hop}")
        return result

    def band_forward(self, history, adjacency, band, trace):
        prefix = f"band.{band}"
        y = self.linear(history.unsqueeze(-1), prefix + ".input")
        skip = self.linear(history, prefix + ".skip0")
        if trace is not None:
            trace.update({prefix + ".history": history, prefix + ".Y0": y, prefix + ".S0": skip})
        for layer in range(self.layers):
            name = f"{prefix}.layer.{layer}"
            batch, channels, length, width = y.shape
            temporal = y.permute(0, 1, 3, 2).reshape(batch * channels, width, length)
            branches = []
            dilation = 2**layer
            for kernel in (2, 3, 6, 7):
                conv = F.conv1d(F.pad(temporal, ((kernel - 1) * dilation, 0)),
                                self.weight(f"{name}.conv.{kernel}.weight"),
                                self.weight(f"{name}.conv.{kernel}.bias"), dilation=dilation)
                branches.append(torch.sigmoid(conv).reshape(batch, channels, width // 4, length).permute(0, 1, 3, 2))
            z = torch.cat(branches, dim=-1)
            graph = self.mixhop(z, adjacency, name + ".plus") + self.mixhop(z, adjacency.T, name + ".minus")
            skip = 0.5 * skip + 0.5 * self.linear((z + graph).mean(dim=2), name + ".skip")
            y = 0.5 * y + 0.5 * self.linear(skip, name + ".res").unsqueeze(2)
            if trace is not None:
                trace.update({name + ".Z": z, name + ".G": graph, name + ".S": skip, name + ".Y": y})
        reduced = self.linear(y + skip.unsqueeze(2), prefix + ".reduce").squeeze(-1)
        prediction = self.linear(F.dropout(reduced, self.dropout, self.training), prefix + ".head")
        if trace is not None:
            trace[prefix + ".prediction"] = prediction
        return prediction

    def forward(self, x, trace=None, timings=None):
        if x.ndim != 3 or x.shape[1:] != (self.lookback, self.channels):
            raise ValueError("expected history [B,lookback,channels]")

        def stage(name, operation):
            if timings is None:
                return operation()
            torch.cuda.synchronize(x.device)
            begin = time.perf_counter()
            value = operation()
            torch.cuda.synchronize(x.device)
            timings[name] = time.perf_counter() - begin
            return value

        history = stage("wavelet_analysis_seconds", lambda: haar_dwt(x.transpose(1, 2), self.levels))
        adjacency = stage("graph_seconds", lambda: self.graph(trace))
        predicted = stage("gp_seconds", lambda: [self.band_forward(part, adjacency, band, trace)
                                                 for band, part in enumerate(history)])
        result = stage("wavelet_synthesis_seconds", lambda: reconstruct_forecast(
            history, predicted, self.lookback, self.horizon)).transpose(1, 2)
        if trace is not None:
            trace["output"] = result
        return result
