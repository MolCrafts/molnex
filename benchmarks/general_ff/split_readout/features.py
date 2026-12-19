"""Construct the compressed, block-padded operator and compare it to raw pair sums."""

from __future__ import annotations

import numpy as np
import torch

from split_readout import kernel as k
from split_readout.kernel import checked


def descriptors(d):
    fit = ~d["site_dev"]
    checked(
        int((~fit).sum()) > 0 and set(d["element"][fit]) == set(k.ELEMENTS),
        "Incomplete fit graph selection",
    )
    transform = k.prepare(d["element"][fit], d["h"][fit])
    site = k.arrays(d["element"], d["q"], d["h"], transform)
    return transform, site


def cuts(d):
    return np.r_[0, np.cumsum(d["n"])]


def pair(d, z, j, pointers):
    first, na, second, nb = d["slices"][j]
    sl = slice(pointers[j], pointers[j + 1])
    checked(
        0 < na <= k.CAP and 0 < nb <= k.CAP and sl.stop - sl.start == na * nb,
        "Invalid matrix padding",
    )
    a = z[first : first + na]
    b = z[second : second + nb]
    return a, b, d["r"][sl].reshape(na, nb), d["unit"][sl].reshape(na, nb, 3)


def pack(d, z, indices, pointers):
    n = len(indices)
    checked(0 < n <= k.BATCH, "Oversized or empty batch")
    a = np.zeros((k.BATCH, k.CAP, k.WIDTH))
    b = np.zeros_like(a)
    r = np.zeros((k.BATCH, k.CAP, k.CAP))
    unit = np.zeros((*r.shape, 3))
    valid = np.zeros(r.shape, dtype=bool)
    for i, j in enumerate(indices):
        left, right, dist, v = pair(d, z, j, pointers)
        p, q = dist.shape
        a[i, :p] = left
        b[i, :q] = right
        r[i, :p, :q] = dist
        unit[i, :p, :q] = v
        valid[i, :p, :q] = True
    return tuple(torch.from_numpy(x) for x in (a, b, r, unit, valid)) + k.constants()


def blocks(d, site, indices, fn=k.design):
    pointers = cuts(d)
    for start in range(0, len(indices), k.BATCH):
        select = indices[start : start + k.BATCH]
        params = pack(d, site, select, pointers)
        yield fn(*params)[: len(select)].numpy()


def compare(d, site, indices, dense):
    gen = np.random.default_rng(8802)
    w = gen.standard_normal((k.FEATURES, 3))
    x = gen.normal(size=(3, 3))
    rotation, _ = np.linalg.qr(x)
    c, u, v, norm = k.constants()
    pointers = cuts(d)
    worst = dict(dense=0.0, exchange=0.0, rotation=0.0, permutation=0.0, export=0.0, derivative=0.0)
    for j, t in zip(indices, dense, strict=True):
        a, b, r, e = pair(d, site, j, pointers)
        p = k.direct(a, b, r, e, w)
        worst["dense"] = max(worst["dense"], float(abs(p - t @ w).max()))
        rev = k.direct(b, a, r.T, -e.transpose(1, 0, 2), w)
        worst["exchange"] = max(
            worst["exchange"], float(abs(rev * np.array([1, -1, -1, -1])[:, None] - p).max())
        )
        turn = k.direct(a, b, r, e @ rotation, w)
        worst["rotation"] = max(
            worst["rotation"], float(abs(turn - np.vstack((p[0], rotation.T @ p[1:]))).max())
        )
        ia, ib = gen.permutation(len(a)), gen.permutation(len(b))
        shuffled = k.direct(a[ia], b[ib], r[ia][:, ib], e[ia][:, ib], w)
        worst["permutation"] = max(worst["permutation"], float(abs(shuffled - p).max()))
        i = torch.from_numpy(a[:, None, :])
        jx = torch.from_numpy(b[None, :, :])
        co = k.coefficients(i, jx, torch.tensor(w), u, v, norm).reshape(*r.shape, len(c), 3)
        curve, _ = k.radial(torch.tensor(r), c)
        export = (co * curve[..., None]).sum((0, 1, 2)).numpy()
        worst["export"] = max(worst["export"], float(abs(p[0] - export).max()))
        y = torch.tensor(r[:, :, None] * e)

        def value(move):
            dist = torch.linalg.vector_norm(y + move, dim=-1)
            return (co * k.radial(dist, c)[0][..., None]).sum((0, 1, 2))

        h = 1e-5
        fd = np.stack(
            [
                ((value(-dx) - value(dx)) / (2 * h)).numpy()
                for dx in torch.eye(3, dtype=torch.float64) * h
            ]
        )
        worst["derivative"] = max(worst["derivative"], float(abs(fd - p[1:]).max()))
    checked(
        worst["derivative"] < 1e-6
        and all(val < 1e-9 for name, val in worst.items() if name != "derivative"),
        ("Inconsistent dense operator", worst),
    )
    return worst
