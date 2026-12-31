"""Bounded valence heads shared by all graphs. No target profile enters the module."""

from __future__ import annotations

import torch
from torch import nn


class Block(nn.Sequential):
    def __init__(self, inputs, width, outputs, *, dtype):
        super().__init__(
            nn.Linear(inputs, width, dtype=dtype), nn.SiLU(), nn.Linear(width, outputs, dtype=dtype)
        )


def paired(x, i, j):
    a, b = x[i], x[j]
    return a + b, (a - b).abs()


class Readout(nn.Module):
    """All features are graph features. The result is a linear energy coefficient basis."""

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
                layer[-1].weight.mul_(0.05)
                layer[-1].bias.zero_()

    def forward(self, x, bi, ba, bp, ai, aa, ap, ti, ta, tp, ii, ip):
        h = self.activation(self.local(x[:, :25]) + self.prior(x[:, 25:]))
        a, b = bi.unbind(1)
        edge = self.edge(torch.cat((*paired(h, a, b), ba), dim=1))
        bond = self.bond(edge).tanh()
        force = bp[:, 1] * torch.exp(1.05 * bond[:, 0])
        expm1 = torch.expm1(bp[:, 2] * (0.18 * bond[:, 1]))
        scale = force * (1 + expm1)
        bk = torch.stack((scale * (1 + expm1), -2 * scale * expm1 / bp[:, 2]), dim=1)

        j, u, v = ai.unbind(1)
        bend = self.angle(torch.cat((h[j], *paired(edge, u, v), aa), dim=1)).tanh()
        k = ap[:, 1] * torch.exp(1.10 * bend[:, 0])
        ak = torch.stack((k, -2 * k * bend[:, 1] * ap[:, 2]), dim=1)

        i, l, f, m, r = ti.unbind(1)
        torsion = self.proper(
            torch.cat((edge[m], *paired(edge, f, r), *paired(h, i, l), ta), dim=1)
        ).tanh()
        coeff = tp + self.amplitudes * torsion
        j, r, s, t = ii.unbind(1)
        features = torch.cat((h[j], (edge[r] + edge[s] + edge[t]) / 3), dim=1)
        improper = self.improper(features).tanh()
        plane = ip * torch.exp(2.35 * improper)
        raw = (bond, bend, torsion, improper)
        return (bk, ak, coeff, plane), raw


def vector(terms):
    return torch.cat([c.reshape(-1) for c in terms])


def tensors(arrays, dtype):
    return tuple(
        torch.as_tensor(x, dtype=dtype if x.dtype.kind == "f" else torch.int64) for x in arrays
    )


@torch.inference_mode()
def infer(net, g):
    dtype = next(net.parameters()).dtype
    out, _ = net(*tensors(g.inputs(), dtype))
    return vector(out).double().numpy()
