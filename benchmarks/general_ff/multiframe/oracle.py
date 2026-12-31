"""Unpacked graph-by-graph reference, plus a separate NumPy evaluation of the grid form."""

from __future__ import annotations

import numpy as np
import torch

from multiframe import kernel


def entries(a, ids):
    atoms = np.cumsum(a["n"]) - a["n"]
    bonds = np.cumsum(a["m"]) - a["m"]
    cells = np.cumsum(a["n"] ** 2) - a["n"] ** 2
    for i in ids:
        n = a["n"][i]
        yield (
            i,
            slice(atoms[i], atoms[i] + n),
            slice(bonds[i], bonds[i] + a["m"][i]),
            slice(cells[i], cells[i] + n * n),
        )


def numpy_table(a, s, edge, w, base):
    at = a[base + "_atom"][s]
    n = len(at)
    i, j = a["ij"][edge].T
    transfer = a[base + "_base"][edge] + 0.125 * np.tanh(a[base + "_bond"][edge] @ w[512:])
    local = (
        a["formal"][s]
        + np.bincount(j, transfer, minlength=n)
        - np.bincount(i, transfer, minlength=n)
    )
    shift = 0.015 * np.tanh(at @ w[:512])
    eq = a["eq"][s]
    sym = (eq[:, None] == eq[None]).astype(float)
    return sym @ (local + shift - shift.mean()) / sym.sum(1)


def teacher(self, ids):
    a = self.arr
    delta = 0.003 * np.sin(0.57 * np.arange(768))
    blocks = []
    for _, s, edge, _ in entries(a, ids):
        charges = [numpy_table(a, s, edge, a[k + "_w"] + delta, k) for k in kernel.BASES]
        blocks.append(np.repeat(np.column_stack(charges), 4, axis=1))
    return np.concatenate(blocks)


def independent(self, ids, w, deploy):
    a = self.arr
    raw = w.detach().cpu().numpy()
    obs = []
    for i, s, edge, g in entries(a, ids):
        n = a["n"][i]
        mat = a["gram"][:, g].reshape(2, n, n)
        xyz = a["xyz"][:, s]
        out = []
        for j in range(8):
            name = kernel.BASES[j // 4]
            theta = a[name + "_w"] + raw[:, j].T.ravel()
            q = numpy_table(a, s, edge, theta, name)
            if abs(q.sum() - a["net"][i]) > 1.0e-10:
                raise ValueError("Charge drift")
            eg = (mat @ q) @ q
            es = eg - 2 * a["linear"][:, s] @ q + a["constant"][:, i]
            third = eg[0] - 2 * a["mbis_linear"][s] @ q + a["mbis_constant"][i]
            mu = (q @ xyz) - a["moment"][:, i]
            m3 = (q @ xyz[0]) - a["mbis_moment"][i]
            out.append(np.column_stack((np.r_[es, third], np.r_[(mu**2).sum(1), m3 @ m3])))
        obs.append(out)
    return float(abs(np.array(obs) - deploy.cpu().numpy()).max())


def reference(self, ids, w):
    a = self.arr

    def t(x):
        return torch.as_tensor(x, dtype=w.dtype, device=w.device)

    results = []
    for i, s, edge, g in entries(a, ids):
        n = a["n"][i]
        left, right = a["ij"][edge].T
        incidence = np.eye(n)[:, right] - np.eye(n)[:, left]
        eq = a["eq"][s]
        sym = t(eq[:, None] == eq[None])
        props = t(a["formal"][s])
        gram = t(a["gram"][:, g].reshape(2, n, n))
        xyz = t(a["xyz"][:, s])
        b = t(a["linear"][:, s])
        c = t(a["constant"][:, i])
        mu = t(a["moment"][:, i])
        out = []
        for j in range(8):
            name = kernel.BASES[j // 4]
            theta = t(a[name + "_w"]) + w[:, j].T.reshape(768)
            transfer = t(a[name + "_base"][edge]) + 0.125 * torch.tanh(
                t(a[name + "_bond"][edge]) @ theta[512:]
            )
            q = props + t(incidence) @ transfer
            shift = 0.015 * torch.tanh(t(a[name + "_atom"][s]) @ theta[:512])
            q = (sym @ (q + shift - shift.mean())) / sym.sum(1)
            v = (gram @ q) @ q
            e = v - 2 * b @ q + c
            m = ((q @ xyz) - mu).square().sum(1)
            mbis = v[0] - 2 * t(a["mbis_linear"][s]) @ q + t(a["mbis_constant"][i])
            dip = (q @ xyz[0] - t(a["mbis_moment"][i])).square().sum()
            out.append(torch.stack([torch.cat((e, mbis[None])), torch.cat((m, dip[None]))], 1))
        results.append(torch.stack(out, 0))
    values = torch.stack(results)
    z = t(kernel.MIX)
    esp = ((0.25 + values[:, :, :, 0]).sqrt() - 0.5).mean(0)
    dip = ((0.01 + values[:, :, :, 1]).sqrt() - 0.1).mean(0)
    e = (z * esp).sum(1)
    m = (z * dip).sum(1)
    loss = e + 3.0 * m + 0.0625 * w.square().sum((0, 2))
    return values, torch.stack((loss, e, m)), values
