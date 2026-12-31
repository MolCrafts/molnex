"""Independent ragged force by translation autograd and host five-point differentiation."""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.packing import ranges
from rigid_force import kernel


def displacements(self, ids, sel, graph):
    a = self.arr
    live = a["has_force"][ids][graph]
    xyz = np.zeros((len(sel), 3))
    xyz[:, 0] = a["r"][sel]
    xyz[live] = a["direction"][sel[live] - self.org_start] * a["r"][sel[live], None]
    return xyz


def reference(self, ids, w):
    a = self.arr
    owner, sel = ranges(a["n"], ids)
    take, inverse = np.unique(np.r_[a["l"][sel], a["u"][sel]], return_inverse=True)

    def t(data):
        return torch.as_tensor(data, device=w.device)

    i, j = t(inverse.reshape(2, -1)).unbind(0)
    h = t(a["features"][take])
    prior = t(a["prior"][take])
    limits = t(a["limits"])
    geom = t(displacements(self, ids, sel, owner))
    gid = t(owner)
    lengths = a["n"][ids].tolist()
    active = t(a["has_force"][ids]).to(w.dtype)
    weight = active / active.sum().clamp_min(1.0)
    results = []
    stats = []
    for arm in range(8):
        k = arm % 2
        coef = kernel.LAMBDAS[arm // 2]
        width = int(a["widths"][k])
        inc = w[:width, arm]
        theta = t(a["start"][:width, k]) + inc
        table = prior * torch.exp(limits * torch.tanh(h[:, :width] @ theta))
        # Differentiate the scalar pair energy with respect to the unscaled
        # translation of the whole right molecule, retaining parameter gradients.
        shift = torch.zeros_like(t(a["force"][ids]), requires_grad=True)
        d = (geom + shift[gid]).square().sum(-1).sqrt()
        bi = table[i]
        bj = table[j]
        exponent = torch.sqrt(bi[:, 1] * bj[:, 1]) * d
        rep = bi[:, 0] * bj[:, 0] * (1 + exponent * (1 + exponent / 3)) * torch.exp(-exponent)
        att = -bi[:, 2] * bj[:, 2] / (d**6 + (bi[:, 3] + bj[:, 3]) ** 6)
        residual = torch.stack([x.sum() for x in (rep + att).split(lengths)])
        grad = torch.autograd.grad(residual.sum(), shift, create_graph=True)[0]
        force = (t(a["cp_force"][ids] + k * a["pol_force"][ids] - a["force"][ids]) - grad) * active[
            :, None
        ]
        e = residual + t(a["cp"][ids] + k * a["pol"][ids] - a["y"][ids])
        d = torch.stack([x.sum() for x in att.split(lengths)]) - t(a["dispersion"][ids])
        results.append(torch.cat([e[:, None], d[:, None], force], 1))
        mix = a["organic"][k]
        mass = t(np.where(a["domain"][ids], mix, 1 - mix))
        energy = ((torch.sqrt(1 + e**2) - 1) * mass).mean()
        dispersion = ((torch.sqrt(1 + d**2) - 1) * mass * t(a["sapt"][ids])).mean()
        f = ((torch.sqrt(1 + (force / 4).square().sum(-1)) - 1) * weight).sum() * int(coef > 0)
        total = energy + 0.025 * dispersion + coef * f + 0.016 * inc.square().sum()
        stats.append(torch.stack((total, energy, dispersion, f)))
    out = torch.stack(results, 1)
    return out, torch.stack(stats, 1), out


def independent(self, ids, w, deploy):
    a = self.arr
    raw = w.detach().cpu().numpy()
    y = deploy.cpu().numpy()
    owner, sel = ranges(a["n"], ids)
    x = displacements(self, ids, sel, owner)
    take, inverse = np.unique(np.r_[a["l"][sel], a["u"][sel]], return_inverse=True)
    cuts = np.cumsum(a["n"][ids], dtype=np.int64) - a["n"][ids]
    errors = []
    for arm in range(8):
        k = arm % 2
        width = a["widths"][k]
        theta = a["start"][:width, k] + raw[:width, arm]
        z = a["features"][take, :width] @ theta
        sites = a["prior"][take] * np.exp(a["limits"] * np.tanh(z))
        l, r = sites[inverse.reshape(2, -1)]
        b = np.sqrt(l[:, 1] * r[:, 1])

        def energy(delta):
            distance = np.linalg.norm(x + delta, axis=1)
            u = b * distance
            v = l[:, 0] * r[:, 0] * np.exp(-u) * (1 + u + u * u / 3)
            v -= l[:, 2] * r[:, 2] / (distance**6 + (l[:, 3] + r[:, 3]) ** 6)
            return np.add.reduceat(v, cuts)

        total = energy(0) + a["cp"][ids] + k * a["pol"][ids] - a["y"][ids]
        errors.append(np.max(np.abs(total - y[:, arm, 0])))
        d = 0.0004
        force = a["cp_force"][ids] + k * a["pol_force"][ids] - a["force"][ids]
        for axis, step in enumerate(np.eye(3) * d):
            force[:, axis] += (
                8 * (energy(-step) - energy(step)) + energy(2 * step) - energy(-2 * step)
            ) / (12 * d)
        errors.append(np.max(np.abs(force * a["has_force"][ids, None] - y[:, arm, 2:])))
    return float(max(errors))
