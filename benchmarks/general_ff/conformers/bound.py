"""Projection of reference molecular dipoles onto one charge-conserving static table.

This is an oracle for the squared residual, never a model or training label.
All positions are in Angstrom and dipole vectors are in Debye.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

from reference import DEBYE


def basis(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("Expected a nonempty equivalence partition")
    groups = mp.core.AtomPartition(labels)
    count = groups.counts
    axes = groups.membership_matrix() / np.sqrt(count)[None, :]
    # The conserved direction in normalized group coefficients is sqrt(count).
    orthogonal = np.linalg.qr(np.sqrt(count[:, None].astype(float)), mode="complete")[0][:, 1:]
    b = axes @ orthogonal
    np.testing.assert_allclose(b.T @ b, np.eye(b.shape[1]), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(b.sum(0), 0.0, rtol=0.0, atol=1e-12)
    return b


def dipole(x, q, induced=None):
    if x.ndim != 3 or x.shape[-1] != 3 or q.shape != (x.shape[1],):
        raise ValueError("Inconsistent table and coordinates")
    if induced is not None and induced.shape != x.shape:
        raise ValueError("Incomplete induced moments")
    centered, _ = mp.op.center_points(x)
    return DEBYE * mp.ff.charge.molecular_dipoles(centered, q, induced)


def projection(x, mu, net, equivalent):
    m, n, c = x.shape
    if (
        c != 3
        or mu.shape != (m, 3)
        or not m
        or len(equivalent) != n
        or not np.isfinite(mu).all()
    ):
        raise ValueError("Mismatched dipoles or atoms")
    b = basis(equivalent)
    q = np.full(n, float(net) / n)
    x0 = mp.op.center_points(x)[0]
    a = DEBYE * np.einsum("mnc,nk->mck", x0, b).reshape(m * c, -1)
    y = (mu - dipole(x, q)).ravel()
    v, _, rank, s = np.linalg.lstsq(a, y, rcond=None)
    residual = a @ v - y
    err = residual.reshape(m, 3)
    check = q + b @ v
    np.testing.assert_allclose(dipole(x, check) - mu, err, rtol=1e-9, atol=1e-8)
    norm = np.linalg.norm(a.T @ residual) / (1 + np.linalg.norm(a) * np.linalg.norm(y))
    if not (np.isfinite(check).all() and abs(check.sum() - net) < 1e-8 and 0 <= norm < 1e-8):
        raise ValueError("Unstable dipole projection")
    return dict(
        rms=float(np.linalg.norm(residual) / np.sqrt(m)),
        rank=int(rank),
        dimensions=b.shape[1],
        normal=float(norm),
        conservation=float(abs(check.sum() - net)),
        maximum=float(abs(check).max()),
        sigma=float(s[rank - 1]) if rank else 0.0,
    )
