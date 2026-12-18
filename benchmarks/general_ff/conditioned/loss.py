"""Use coordinates to parameterize once and score against the MBIS source."""

from __future__ import annotations

import torch

from medium.objective import importance
from routed.effective_loss import objective as point_loss

METRICS = ("esp", "dipole", "charge", "correction")
WEIGHTS = (0.5, 2.0, 0.0, 0.5)


def objective(net, g, weights):
    q, q0 = net(g)
    _, v, _ = point_loss(lambda _: q, g, weights[:3])
    n = g["n"]
    residual = (q - q0).square() * g["mask"]
    change = residual.new_zeros(len(n)).index_add(0, g["owner"], residual)
    rms = (change / n.clamp_min(1)).clamp_min(1e-12).sqrt()
    metrics = torch.cat((v, rms[:, None]), 1)
    scale = importance(g["net"]) * (n > 0)
    return ((metrics @ weights) * scale).sum() / scale.sum(), metrics, (q, q0)
