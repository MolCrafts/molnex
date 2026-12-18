"""Dual static table supervision. Coordinates are used only after graph inference."""

from __future__ import annotations

import torch

from permanent import METRICS as PHYSICAL
from permanent import scores
from routed.effective_loss import objective as effective

METRICS = ("point_esp", "point_dipole", "point_charge", *PHYSICAL)
# The core electron parameters are frozen. Their deviation is a diagnostic.
WEIGHTS = (0.50, 1.0, 0.50, 0.50, 1.0, 16.0, 32.0, 32.0, 16.0, 0.0)


def importance(net):
    """Modest, fixed extra weight for rare charged states; metrics are unweighted."""
    return 1.0 + 0.50 * (net.abs() > 0.5).double() + 1.5 * (net.abs() > 1.5).double()


def objective(net, b, weights):
    out = net(b)
    q = out["effective"]
    physical = out["physical"]
    _, point, _ = effective(lambda _: q, b, weights[:3])
    metrics = torch.cat((point, scores(b, physical)), 1)
    # Only a molecule's own formal charge sets its weighting.
    scale = importance(b["net"]) * (b["n"] > 0)
    loss = ((metrics @ weights) * scale).sum() / scale.sum()
    penalty = (torch.relu(0.05 - physical["valence"]).square() * b["mask"]).sum()
    return loss + 10 * penalty / (b["n"] > 0).sum(), metrics, out
