"""Ragged scalar-autograd reference with host-side per-arm mixing."""

from __future__ import annotations

import numpy as np
import torch

from medium_fit import kernel
from rigid_force import oracle as parent

independent = parent.independent


def reference(self, ids, w):
    raw, _, deploy = parent.reference(self, ids, w)
    a = self.arr
    active = a["has_force"][ids]
    stats = []
    for j in range(len(kernel.ARMS)):
        tau = kernel.TAU[j // 2]
        share = np.ones(len(ids))
        share[active] = 1.0 - tau
        share[a["medium"][ids]] = tau
        mass = torch.as_tensor(share, device=w.device)
        mask = torch.as_tensor(a["sapt"][ids], device=w.device)
        e = ((torch.sqrt(1 + raw[:, j, 0].square()) - 1) * mass).mean() / 2
        d = ((torch.sqrt(1 + raw[:, j, 1].square()) - 1) * mass * mask).mean() / 2
        per = torch.sqrt(1 + (raw[:, j, 2:] / 4).square().sum(-1)) - 1
        f = (per * mass).sum() / max(int(active.sum()), 1)
        total = e + 0.025 * d + 4 * f + 0.016 * w[:, j].square().sum()
        stats.append(torch.stack([total, e, d, f]))
    return raw, torch.stack(stats, 1), deploy
