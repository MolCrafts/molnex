"""R138-compatible covalent graph model and its physical supervision.

Graph features deliberately contain no coordinates, targets or source IDs.
Transfer along a bond is antisymmetric by construction. Group averaging is
performed independently per connected graph.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.functional import silu

from reference import DEBYE


def group_mean(value, group, count):
    sums = torch.zeros_like(value).index_add(0, group, value)
    return sums.index_select(0, group) / count.view(-1, *([1] * (value.ndim - 1)))


class GraphEncoder(nn.Module):
    """Mean message passing from the frozen R138 reference, with prepacked degrees."""

    def __init__(self, layers, width, node=24, edge=6):
        super().__init__()
        self.node = nn.Linear(node, width)
        self.message = nn.ModuleList(nn.Linear(width + edge, width) for _ in range(layers))
        self.mix = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(layers))

    def forward(self, g):
        h = silu(self.node(g["node"]))
        i, j = g["pairs"].unbind(1)
        send, receive = torch.cat([i, j]), torch.cat([j, i])
        both = torch.cat([g["edge"], g["edge"]])
        for message, mix in zip(self.message, self.mix, strict=True):
            sent = silu(message(torch.cat([h.index_select(0, send), both], 1)))
            mean = torch.zeros_like(h).index_add(0, receive, sent) / g["degree"][:, None]
            h = h + silu(mix(torch.cat([h, mean], 1)))
        return h


class ChargeReadout(nn.Module):
    """Bond increments and tied charges for the E1 and E2 controls."""

    def __init__(self, layers=5, width=192):
        super().__init__()
        self.encoder = GraphEncoder(layers, width)
        self.bond = nn.Linear(2 * width + 6, width)
        self.transfer = nn.Linear(width, 1)
        nn.init.zeros_(self.transfer.weight)
        nn.init.zeros_(self.transfer.bias)

    def forward(self, g):
        h = self.encoder(g)
        i, j = g["pairs"].unbind(1)
        hi, hj = h.index_select(0, i), h.index_select(0, j)
        a = self.transfer(silu(self.bond(torch.cat([hi, hj, g["edge"]], 1))))
        b = self.transfer(silu(self.bond(torch.cat([hj, hi, g["edge"]], 1))))
        moved = (a - b).flatten()
        q = g["formal"].index_add(0, j, moved).index_add(0, i, -moved)
        return group_mean(q, g["equivalent"], g["count"])


def observables(b, q):
    """Per molecule ESP RMSE, molecular dipole vector error, atomic MBIS RMSE."""
    v = q * b["mask"]
    flat = q.new_zeros(b["gram"].shape[0] * b["gram"].shape[1])
    padded = flat.index_add(0, b["slot"], v).view(b["gram"].shape[:2])
    product = torch.bmm(b["gram"], padded.unsqueeze(2)).squeeze(2)
    linear = v.new_zeros(len(b["n"])).index_add(0, b["owner"], v * b["rhs"])
    esp = ((product * padded).sum(1) - 2 * linear + b["const"]).clamp_min(1e-12).sqrt()
    p = torch.zeros_like(b["dipole"]).index_add(0, b["owner"], v[:, None] * b["x"])
    dip = torch.linalg.vector_norm(p - b["dipole"], dim=1) * DEBYE
    atom = linear.new_zeros(linear.shape).index_add(
        0, b["owner"], (v - b["q"]).square() * b["mask"]
    )
    atom = (atom / b["n"].clamp_min(1)).clamp_min(1e-12).sqrt()
    return torch.stack([esp, dip, atom], 1)


def objective(net, b, weights):
    q = net(b)
    scores = observables(b, q)
    live = b["n"] > 0
    loss = ((scores[:, :2] @ weights) * live).sum() / live.sum()
    return loss, scores, q
