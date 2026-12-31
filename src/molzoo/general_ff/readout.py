"""Trainable valence readout and inference for the two frozen parameter sets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import packing
from .precision import full_precision
from .validation import require


class Block(nn.Sequential):
    def __init__(self, inputs, width, outputs, *, dtype):
        super().__init__(
            nn.Linear(inputs, width, dtype=dtype), nn.SiLU(), nn.Linear(width, outputs, dtype=dtype)
        )


def paired(x, i, j):
    """Sum and absolute difference are invariant under endpoint exchange."""
    a, b = x.index_select(0, i), x.index_select(0, j)
    return a + b, (a - b).abs()


class Readout(nn.Module):
    """Bounded coefficient corrections on symmetry-compressed graphs.

    The coefficient families are bonds, angles, proper and improper torsions.
    Return the four unscaled activations as well, for training regularization.
    """

    def __init__(self, width=64, *, dtype=torch.float32):
        super().__init__()
        self.width = width
        self.local = nn.Linear(25, width, dtype=dtype)
        self.prior = nn.Linear(512, width, bias=False, dtype=dtype)
        self.activation = nn.SiLU()
        self.edge = nn.Sequential(Block(2 * width + 13, 2 * width, width, dtype=dtype), nn.SiLU())
        self.bond = Block(width, width, 2, dtype=dtype)
        self.angle = Block(3 * width + 7, 2 * width, 2, dtype=dtype)
        self.proper = Block(5 * width + 8, 2 * width, 6, dtype=dtype)
        self.improper = Block(2 * width, width, 1, dtype=dtype)
        self.register_buffer(
            "amplitudes", torch.tensor([4.0, 5.5, 2.3, 1.25, 0.65, 0.45], dtype=dtype)
        )
        with torch.no_grad():
            for layer in (self.bond, self.angle, self.proper, self.improper):
                final = layer[-1]
                if not isinstance(final, nn.Linear) or final.bias is None:
                    raise TypeError("Expected a linear valence output with bias")
                final.weight.mul_(0.05)
                final.bias.zero_()

    def forward(self, x, bi, ba, bp, ai, aa, ap, ti, ta, tp, ii, ip):
        h = self.activation(self.local(x[:, :25]) + self.prior(x[:, 25:]))
        a, b = bi.unbind(1)
        edge = self.edge(torch.cat((*paired(h, a, b), ba), dim=1))
        bond = self.bond(edge).tanh()
        force = bp[:, 1] * torch.exp(1.05 * bond[:, 0])
        shift = torch.expm1(bp[:, 2] * (0.18 * bond[:, 1]))
        scale = force * (1 + shift)
        bk = torch.stack((scale * (1 + shift), -2 * scale * shift / bp[:, 2]), dim=1)

        j, u, v = ai.unbind(1)
        bend = self.angle(torch.cat((h.index_select(0, j), *paired(edge, u, v), aa), 1)).tanh()
        k = ap[:, 1] * torch.exp(1.10 * bend[:, 0])
        ak = torch.stack((k, -2 * k * bend[:, 1] * ap[:, 2]), dim=1)

        i, last, f, m, r = ti.unbind(1)
        torsion = self.proper(
            torch.cat((edge.index_select(0, m), *paired(edge, f, r), *paired(h, i, last), ta), 1)
        ).tanh()
        coeff = tp + self.amplitudes * torsion
        j, r, s, t = ii.unbind(1)
        neighbors = edge.index_select(0, r) + edge.index_select(0, s) + edge.index_select(0, t)
        improper = self.improper(torch.cat((h.index_select(0, j), neighbors / 3), 1)).tanh()
        plane = ip * torch.exp(2.35 * improper)
        return (bk, ak, coeff, plane), (bond, bend, torsion, improper)


def vector(terms) -> torch.Tensor:
    return torch.cat([c.reshape(-1) for c in terms])


@dataclass(frozen=True)
class Heads:
    """The joint model mixes linear coefficients, never projected parameters."""

    primary: Readout
    late: Readout | None = None
    primary_fraction: float = 1.0

    def __post_init__(self):
        require(
            0 <= self.primary_fraction <= 1
            and (self.late is not None or self.primary_fraction == 1),
            "Invalid mixture weight",
        )


@torch.inference_mode()
def predict_many(
    nets_by_name: Mapping[str, Heads], graphs: Sequence, *, batched: bool = False
) -> dict[str, list[np.ndarray]]:
    """Predict one or more readouts in graph order, sharing all common networks.

    The batched form performs one forward per distinct network on a disjoint
    union of graphs. It changes the shape of FP32 GEMMs and is opt-in. The
    default uses the historical per-graph matrix sizes.
    """
    require(nets_by_name and len(graphs) > 0, "Missing readout or graphs")
    require(type(batched) is bool, "Invalid batching switch")
    nets = dict.fromkeys(
        net for heads in nets_by_name.values() for net in (heads.primary, heads.late) if net
    )
    dtype = next(iter(nets)).local.weight.dtype
    require(all(net.local.weight.dtype == dtype for net in nets), "Mixed readout precision")
    result = {name: [] for name in nets_by_name}

    def evaluate(inputs):
        outputs = {net: vector(net(*inputs)[0]).double() for net in nets}
        for name, heads in nets_by_name.items():
            values = outputs[heads.primary]
            if heads.late is not None:
                values = outputs[heads.late].lerp(values, heads.primary_fraction)
            yield name, values.numpy()

    with full_precision(dtype):
        if batched and len(graphs) > 1:
            inputs, counts = packing.valence([g.inputs() for g in graphs], dtype)
            widths = counts @ packing.ORDERS
            indices = packing.coefficient_indices(counts, int(widths.max()) + 1)
            indices = indices[indices < widths.sum()]
            boundaries = np.cumsum(widths)[:-1]
            for name, v in evaluate(inputs):
                require(len(v) == len(indices) and np.isfinite(v).all(), "Invalid prediction")
                result[name] = list(np.split(v[indices], boundaries))
        else:
            for g in graphs:
                for name, v in evaluate(packing.single(g.inputs(), dtype)):
                    require(v.shape == (g.width,) and np.isfinite(v).all(), "Invalid prediction")
                    result[name].append(v)
    return result


def predict(nets: Heads, graphs: Sequence, *, batched: bool = False) -> list[np.ndarray]:
    return predict_many({"one": nets}, graphs, batched=batched)["one"]
