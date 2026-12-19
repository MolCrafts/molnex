"""Static point charges scored against full physical source potentials during training."""

from __future__ import annotations

import torch

from reference import COULOMB, DEBYE

METRICS = ("esp", "dipole", "charge")
WEIGHTS = (0.5, 1.0, 0.5)


def objective(net, b, weights):
    q = net(b)
    owner, mask = b["owner"], b["mask"]
    n = b["n"]

    def reduce(v):
        return v.new_zeros((len(n), v.shape[1])).index_add(0, owner, v * mask[:, None])

    dq = q - b["q"]
    # Factor out 1/r. The point prediction has neither a penetration term nor
    # local moments. Source moments already use the physical sign.
    dx = b["probes"].index_select(0, owner) - b["x"][:, None, :]
    r = dx.norm(dim=-1).clamp_min(1e-5)
    unit = dx / r[:, :, None]
    t = r[:, :, None] * b["width"][:, None, :]
    pen = (b["pop"][:, None, :] * (1 + 0.5 * t) * torch.exp(-t)).sum(2)
    dip = (unit * b["mu"][:, None, :]).sum(2)
    quad = (torch.bmm(unit, b["theta"]) * unit).sum(2)
    residual = COULOMB * (dq[:, None] - pen - (dip + quad / r) / r) / r
    esp = reduce(residual).square().mean(1).clamp_min(1e-12).sqrt()
    moment = torch.linalg.vector_norm(reduce(dq[:, None] * b["x"] - b["mu"]), dim=1) * DEBYE
    atom = (reduce(dq[:, None].square()).flatten() / n.clamp_min(1)).clamp_min(1e-12).sqrt()
    values = torch.stack((esp, moment, atom), 1)
    live = n > 0
    return ((values @ weights) * live).sum() / live.sum(), values, q
