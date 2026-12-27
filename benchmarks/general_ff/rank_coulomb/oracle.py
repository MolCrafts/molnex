"""Direct, unpadded per-arm calculations and independent long-double overlap checks."""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.packing import ranges
from molpot.potentials.elec.slater import slater_overlap
from rank_coulomb import kernel


def reference(self, ids, w):
    a = self.arr

    def t(data):
        return torch.as_tensor(data, device=self.device)

    _, sel = ranges(a["n"], ids)
    i = t(a["l"][sel].astype(np.int64))
    j = t(a["u"][sel].astype(np.int64))
    r = t(a["r"][sel])
    lengths = a["count"].tolist()
    n = a["n"][ids].tolist()
    features = t(a["features"])
    fields = t(a["fields"])
    xyz = t(a["xyz"])
    ca = fields[i, 3]
    cb = fields[j, 3]
    mu_mask = t(np.flatnonzero(a["anchor"] == 1))
    target = t(a["mu"])[mu_mask]
    v = []
    logs = []
    exported = []
    for arm, (rank, kind, group) in enumerate(kernel.ORDERS):
        w0 = w[:, arm] * w.new_tensor(kernel.ACTIVE[arm])
        dv, dk = torch.tanh(features @ w0).unbind(-1)
        center = torch.stack([block.mean() for block in dv.split(lengths)])
        owner = t(np.repeat(np.arange(len(lengths)), a["count"]))
        q = fields[:, 0] + 0.15 * (dv - center[owner])
        k = fields[:, 2] * torch.exp(0.2 * dk)
        va = ca - q[i]
        vb = cb - q[j]

        def evaluate(width):
            ka = width[i]
            kb = width[j]
            pa = (1.0 - (1.0 + 0.5 * ka * r) * torch.exp(-ka * r)) / r
            pb = (1.0 - (1.0 + 0.5 * kb * r) * torch.exp(-kb * r)) / r
            cross = ca * cb / r - va * cb * pa - vb * ca * pb + va * vb * slater_overlap(r, ka, kb)
            sums = torch.stack([z.sum() for z in cross.split(n)])
            energy = kernel.COULOMB * sums
            if rank:
                h = t(a["angular"][sel, 2 * rank - 2 : 2 * rank])
                correction = h[:, 0] * (q[i] - fields[i, 0]) + h[:, 1] * (q[j] - fields[j, 0])
                energy = (
                    energy
                    + t(a["delta"][ids, rank - 1])
                    + torch.stack([v.sum() for v in correction.split(n)])
                )
            return energy - t(a["y"][ids])

        err = evaluate(k)
        pred = evaluate(torch.round(k / 0.025) * 0.025)
        ratio = (0.50, 0.50, 0.0) if group == "old" else (0.50, 0.25, 0.25)
        mass = t(np.array([ratio[d] for d in a["domain"][ids]]))
        e = ((torch.sqrt(1 + err.square()) - 1) * mass).mean()
        m = e * 0.0
        if kind == "qk":
            moments = torch.stack([z.sum(0) for z in (xyz * q[:, None]).split(lengths)])
            if rank:
                moments = moments + t(a["local"])
            residual = moments[mu_mask] - target
            penalty = torch.sqrt(1 + residual.square().sum(-1)) - 1
            old = penalty[mu_mask < 624].mean()
            m = old if group == "old" else 0.5 * (old + penalty[mu_mask >= 624].mean())
        loss = e + 0.25 * m + 0.016 * w0.square().sum()
        v.append(err)
        logs.append(torch.stack((loss, e, m)))
        exported.append(pred)
    return torch.stack(v, 1), torch.stack(logs, 1), torch.stack(exported, 1)


def overlap(r, k, l):
    # Unequal exponents on the export grid differ by >= 0.025. Accumulate
    # the direct partial fractions in host extended precision.
    x, y = k * r, l * r
    equal = k == l
    d = np.where(equal, 1, k**2 - l**2)
    a = np.exp(-x) * l**4 * ((3 * k**2 - l**2) / d**3 + x / (2 * d**2))
    b = np.exp(-y) * k**4 * ((k**2 - 3 * l**2) / d**3 + y / (2 * d**2))
    return np.where(equal, np.exp(-x) * (1 + 11 * x / 16 + 3 * x**2 / 16 + x**3 / 48), a + b)


def independent(self, ids, w, deploy):
    a = self.arr
    raw = w.detach().cpu().numpy()
    u = a["features"] @ raw.reshape(256, -1)
    v = np.tanh(u.reshape(-1, len(kernel.ARMS), 2)) * np.array(kernel.ACTIVE)[None, :, :]
    owners = np.repeat(np.arange(self.ng), a["count"])
    offsets = np.cumsum(a["count"]) - a["count"]
    avg = np.add.reduceat(v[:, :, 0], offsets, axis=0) / a["count"][:, None]
    q = a["fields"][:, 0, None] + 0.15 * (v[:, :, 0] - avg[owners])
    k = 0.025 * np.rint(a["fields"][:, 2, None] * np.exp(0.2 * v[:, :, 1]) / 0.025)
    _, sel = ranges(a["n"], ids)

    def terms(side):
        ix = a[side][sel]
        charge = q[ix].astype(np.longdouble)
        core = a["fields"][ix, 3, None].astype(np.longdouble)
        return charge, core, core - charge, k[ix].astype(np.longdouble)

    qa, ca, va, ka = terms("l")
    qb, cb, vb, kb = terms("u")
    d = a["r"][sel, None].astype(np.longdouble)
    delta = (
        qa * qb
        + va * cb * (1 + 0.5 * ka * d) * np.exp(-ka * d)
        + vb * ca * (1 + 0.5 * kb * d) * np.exp(-kb * d)
        - va * vb * overlap(d, ka, kb)
    )
    off = np.cumsum(a["n"][ids]) - a["n"][ids]
    energy = kernel.COULOMB * np.add.reduceat(delta / d, off, axis=0)
    for col, (rank, _, _) in enumerate(kernel.ORDERS):
        if not rank:
            continue
        field = a["angular"][sel, 2 * rank - 2 : 2 * rank]
        extra = np.column_stack(
            (qa[:, col] - a["fields"][a["l"][sel], 0], qb[:, col] - a["fields"][a["u"][sel], 0])
        )
        angular = np.sum(field * extra, axis=1)
        energy[:, col] += np.add.reduceat(angular, off) + a["delta"][ids, rank - 1]
    diff = energy - a["y"][ids, None] - deploy.cpu().numpy()
    return float(abs(diff).max())
