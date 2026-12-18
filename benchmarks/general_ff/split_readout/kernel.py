"""Graph-conditioned symmetric coefficients and the fixed-size energy/force operator.

The small linear readout has an exact ridge solution. No coordinate or partner
identity is an input of the site encoder. Coefficients are fixed at export.
"""

from __future__ import annotations

import math

import numpy as np
import torch

ELEMENTS = (1, 6, 7, 8, 9, 15, 16, 17)
CHEM = (1, 1, 6, 6, 7, 7, 7, 8, 8, 8, 9, 17, 15, 15, 16, 16)
ENV = 8
WIDTH = 2 * len(ELEMENTS) + ENV
TRI = WIDTH * (WIDTH + 1) // 2
CENTERS = (1.45, 1.95, 2.55, 3.40)
START = 4.25
STOP = 5.50
BATCH = 32
CAP = 20
FEATURES = TRI * len(CENTERS)
SCALE = 0.25
L2 = 1e-4


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def channels(z):
    z = np.asarray(z)
    checked(
        z.ndim == 1 and z.dtype.kind in "iu" and len(z) > 0 and np.isin(z, ELEMENTS).all(),
        "Unsupported elements",
    )
    return (z[:, None] == np.asarray(ELEMENTS)).astype(float)


def prepare(z, h):
    """Eight directions from graph descriptors of the training atoms alone."""
    z = np.asarray(z)
    h = np.asarray(h)
    one = channels(z)
    counts = one.sum(0)
    checked(
        h.shape == (len(z), 256) and np.isfinite(h).all() and min(counts) > 0,
        "Missing training elements or invalid descriptors",
    )
    centers = one.T @ h / counts[:, None]
    diff = h - one @ centers
    ev, vec = np.linalg.eigh(diff.T @ diff / len(h))
    eigen = ev[::-1][:ENV]
    checked(eigen[-1] > 1e-10, "No independent environment features")
    matrix = vec[:, ::-1][:, :ENV].copy()
    sign = np.sign(matrix[np.argmax(abs(matrix), axis=0), np.arange(ENV)])
    return dict(
        centers=centers, transform=matrix * (sign / np.sqrt(eigen)), eigen=eigen, counts=counts
    )


def encode(one, q, h, centers, transform):
    env = torch.tanh((h - one @ centers) @ transform) / math.sqrt(ENV)
    return torch.cat([one, one * q[:, None], env], dim=1)


def constants():
    u, v = torch.triu_indices(WIDTH, WIDTH)
    norm = torch.where(u == v, 1.0, 2.0).double().sqrt()
    return torch.tensor(CENTERS, dtype=torch.float64), u, v, norm


def radial(r, c):
    """Unit basis and minus its derivative. Safe for padding and the exact origin."""
    x = r[..., None] / c
    unit = 1 / (1 + x.pow(12))
    force = (12 / c) * x.pow(11) * unit.square()
    t = ((r[..., None] - START) / (STOP - START)).clamp(min=0.0, max=1.0)
    window = (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())
    slope = (30 / (STOP - START)) * t.square() * (1 - t).square()
    return unit * window, force * window + unit * slope


def pair_basis(a, b, u, v, norm):
    return ((a[..., u] * b[..., v] + a[..., v] * b[..., u]) * 0.5) * norm


def coefficients(a, b, weights, u, v, norm):
    """Four fixed scalar coefficients per atom pair and enabled output."""
    return pair_basis(a, b, u, v, norm) @ weights.reshape(len(CENTERS), TRI, -1).transpose(
        0, 1
    ).flatten(1)


def design(left, right, distance, direction, valid, c, u, v, norm):
    """Return (batch, [energy, Fx, Fy, Fz], 1200) for a fixed shape batch."""
    b, f = radial(distance, c)
    d = (
        torch.cat((b[..., None, :], direction[..., None] * f[..., None, :]), dim=-2)
        * valid[..., None, None]
    )
    # Reduce pairs by contracting inside each two-fragment matrix. Each direction
    # and radial component has its own small matrix product.
    k = d.permute(0, 3, 4, 1, 2).flatten(1, 2)
    cross = left.transpose(1, 2)[:, None] @ (k @ right[:, None])
    sym = (cross[:, :, u, v] + cross[:, :, v, u]) * (0.5 * norm)
    return sym.reshape(left.shape[0], 4, FEATURES)


def arrays(z, q, h, projection):
    one = channels(z)
    q = np.asarray(q)
    checked(
        q.shape == (len(z),)
        and h.shape == (len(z), 256)
        and np.isfinite(q).all()
        and np.isfinite(h).all(),
        "Bad graph inputs",
    )
    ret = encode(
        *(
            torch.as_tensor(x, dtype=torch.float64)
            for x in (one, q, h, projection["centers"], projection["transform"])
        )
    )
    return ret.numpy()


def direct(a, b, r, d, w):
    """Independent, unpacked pair reduction for export and regression tests."""
    check = np.asarray(w, dtype=float)
    checked(check.ndim == 2 and check.shape[0] == FEATURES, "Wrong coefficients")
    left, right = np.triu_indices(WIDTH)
    square = np.zeros((len(CENTERS), WIDTH, WIDTH, w.shape[1]))
    packed = (
        check.reshape(len(CENTERS), TRI, w.shape[1])
        / np.sqrt(np.where(left == right, 1.0, 2.0))[None, :, None]
    )
    square[:, left, right] = packed
    square[:, right, left] = packed
    coef = np.einsum("ia,kabt,jb->ijkt", a, square, b, optimize=True)
    basis, force = radial(torch.as_tensor(r), constants()[0])
    val = np.einsum("ijk,ijkt->t", basis.numpy(), coef)
    grad = np.einsum("ijx,ijk,ijkt->xt", d, force.numpy(), coef)
    return np.vstack([val[None, :], grad])
