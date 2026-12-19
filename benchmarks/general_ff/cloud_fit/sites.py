"""Per-graph exponent and charge correction with a conserved total charge."""

from __future__ import annotations

import molpy as mp
import numpy as np
from spherical import GRID

from chemistry import mapped_mol
from cross_domain import context
from generalization import channels

WIDTH = 256
RANGE_Q = 0.15
RANGE_K = 0.20


def table_input(site, hidden, transform):
    _, sym = context.symmetrize(site, hidden)
    block, _ = context.basis(site, sym, transform)
    base = block[:, 0, :192]
    return augment(site, base)


def augment(site, base):
    mol = mapped_mol(site["smiles"])
    if mol.atomic_numbers().tolist() != site["z"]:
        raise ValueError("Incorrect element order")
    eq = np.asarray(mp.perceive.perceive_symmetry_classes(mol), dtype=np.int64)
    cat = channels.classify(mol)
    one = np.eye(16)[cat]
    q, eff, k, core = [np.array(site[col], float) for col in ("q", "effective", "grid", "core")]
    n = len(q)
    if (
        not np.all(core > np.maximum(q, eff))
        or (k <= 0.5).any()
        or max(abs(q.sum() - site["net"]), abs(eff.sum() - site["net"])) > 1e-10
    ):
        raise ValueError("Missing population or charge invariant")
    h = np.concatenate(
        [base, one, one * q[:, None], one * (k[:, None] - 4.0), 3 * one * (eff - q)[:, None]],
        axis=1,
    )
    fields = np.column_stack([q, eff, k, core])
    if h.shape != (n, WIDTH) or not np.isfinite(h).all() or not np.isfinite(fields).all():
        raise ValueError("Invalid frozen descriptors")
    np.testing.assert_allclose(h, h[eq], atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(fields, fields[eq], atol=1e-10, rtol=0.0)
    return h, fields


def correct(h, fields, w, use_effective, continuous=False):
    if w.shape != (WIDTH, 2) or not np.isfinite(w).all():
        raise ValueError("Invalid static readout")
    dv, dk = np.tanh(h @ w).T
    base = fields[:, int(use_effective)]
    q = base + RANGE_Q * (dv - np.mean(dv))
    k = fields[:, 2] * np.exp(RANGE_K * dk)
    if not continuous:
        k = GRID * np.rint(k / GRID)
    if not (k > 0).all() or abs(q.sum() - base.sum()) > 1e-10 or not (q < fields[:, 3]).all():
        raise ValueError("Invalid cloud")
    return q, k


def parameters(site, hidden, transform, w, use_effective):
    h, f = table_input(site, hidden, transform)
    q, k = correct(h, f, w, use_effective)
    return dict(
        q=q.tolist(),
        grid=k.tolist(),
        core=f[:, 3].tolist(),
        z=site["z"],
        net=site["net"],
        smiles=site["smiles"],
    )
