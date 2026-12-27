"""One alternative readout for the non-Coulomb terms, with analytic translation forces."""

from __future__ import annotations

import numpy as np
import torch

from split_readout import features
from split_readout import kernel as k
from split_readout.kernel import checked

RATES = (1.5, 2.5, 4.0, 6.0)
REFERENCE = 1.5


def radial(r, rates):
    x = r[..., None] * rates
    reference = REFERENCE * rates
    factor = torch.exp(reference - x) / (1 + reference + reference.square() / 3)
    y = factor * (1 + x + x.square() / 3)
    force = (rates / 3) * x * (1 + x) * factor
    t = ((r[..., None] - k.START) / (k.STOP - k.START)).clamp(min=0.0, max=1.0)
    window = (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())
    minus_deriv = (30 / (k.STOP - k.START)) * t.square() * (1 - t).square()
    return y * window, force * window + y * minus_deriv


def design(left, right, distance, direction, valid, c, u, v, norm):
    values, slopes = radial(distance, c.new_tensor(RATES))
    columns = torch.cat([values[..., None, :], direction[..., None] * slopes[..., None, :]], dim=-2)
    weighted = (columns * valid[..., None, None]).permute(0, 3, 4, 1, 2).flatten(1, 2)
    z = left.transpose(1, 2)[:, None] @ (weighted @ right[:, None])
    tri = (z[:, :, u, v] + z[:, :, v, u]) * (0.5 * norm)
    return tri.reshape(left.shape[0], 4, k.FEATURES)


def basis(r):
    # Independent table evaluator. Use a centered exponential to avoid
    # overflow in the tail and expand the quintic in its second form.
    r = np.asarray(r, dtype=float)
    checked(np.isfinite(r).all() and np.all(r >= 0), "Invalid radius")
    w = np.asarray(RATES)
    x = r[..., None] * w
    q = REFERENCE * w
    e = np.exp(-w * (r[..., None] - REFERENCE)) / (q * q + 3 * q + 3)
    b = e * (x * x + 3 * x + 3)
    f = w * e * x * (1 + x)
    t = np.clip((r[..., None] - k.START) / (k.STOP - k.START), 0, 1)
    s = 1 - t**3 * (10 + t * (6 * t - 15))
    slope = 30 * t * t * (t - 1) ** 2 / (k.STOP - k.START)
    return b * s, f * s + b * slope


def manual(a, b, r, u, w):
    lo, hi = np.triu_indices(k.WIDTH)
    norm = np.where(lo == hi, 1.0, np.sqrt(2.0))
    packed = (a[:, None, lo] * b[None, :, hi] + a[:, None, hi] * b[None, :, lo]) * (norm / 2)
    coeff = (
        packed @ w.reshape(len(RATES), k.TRI, -1).transpose(1, 0, 2).reshape(k.TRI, -1)
    ).reshape(*r.shape, len(RATES), -1)
    value, slope = basis(r)
    energy = np.einsum("abrc,abr->c", coeff, value)
    force = np.einsum("abrc,abr,abd->dc", coeff, slope, u)
    return np.vstack((energy, force))


def parity(d, z, ids, mat):
    rng = np.random.default_rng(9901)
    w = rng.normal(size=(k.FEATURES, 3))
    rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    pointers = features.cuts(d)
    worst = dict(dense=0.0, derivative=0.0, exchange=0.0, rotation=0.0, permutation=0.0)
    for j, x in zip(ids, mat, strict=True):
        a, b, r, u = features.pair(d, z, j, pointers)
        ref = manual(a, b, r, u, w)
        ia, ib = rng.permutation(len(a)), rng.permutation(len(b))
        errors = dict(
            dense=x @ w - ref,
            exchange=manual(b, a, r.T, -u.transpose(1, 0, 2), w)
            - ref * np.array([1, -1, -1, -1])[:, None],
            permutation=manual(a[ia], b[ib], r[ia][:, ib], u[ia][:, ib], w) - ref,
            rotation=manual(a, b, r, u @ rot, w) - np.vstack([ref[0], rot.T @ ref[1:]]),
        )
        step = 1.0e-5
        xyz = r[..., None] * u
        derivatives = []
        for dx in step * np.eye(3):
            left = manual(a, b, np.linalg.norm(xyz - dx, axis=-1), u, w)[0]
            right = manual(a, b, np.linalg.norm(xyz + dx, axis=-1), u, w)[0]
            derivatives.append((left - right) / (2 * step))
        errors["derivative"] = np.array(derivatives) - ref[1:]
        for name, val in errors.items():
            worst[name] = max(worst[name], float(abs(val).max()))
    checked(
        worst["derivative"] < 1.0e-6
        and all(v < 1e-9 for n, v in worst.items() if n != "derivative"),
        ("Operator error", worst),
    )
    return worst
