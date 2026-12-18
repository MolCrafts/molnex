"""Signed train-only grid reader, and the point-probe limit of the native source."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np
import torch

import reference
from field_response import common as c
from field_response.common import require
from molecular_anchor import evaluate as old
from molecular_anchor import operator as op
from native_rank import frames
from recorded_sources import sources_for

SPEC = "53267a5487f5b28bc64c8fc89b5a9671bda85a4f315569345e29084e45604e06"
PILOT = "5244acbc22f70a0228d3f7aa39b5d977fd49335a249993cbf276db52b8b9332c"
SHELLS = (1.10, 1.30, 1.60)
TRAIN = (0, 2)


def load(root, phase, token, expected, model=None):
    path = root / f"records/{phase}.npz"
    receipt = path.with_suffix(".json")
    meta = c.read(receipt, token)
    code = sources_for(receipt)
    result = meta["signature"]
    parent = "fit" if phase == "pilot" else phase
    require(
        phase in ("pilot", "fit", "dev", "confirm")
        and (phase in ("dev", "confirm")) == (model is not None)
        and c.digest(root / "evidence/spec.md") == SPEC == result["spec"]
        and result["shells"] == list(SHELLS)
        and result["size"] == 48
        and meta["source"] == old.MOMENTS[parent]
        and meta["phase"] == phase
        and meta["model"] == model
        and meta["pilot"] == (None if phase == "pilot" else PILOT)
        and result["program"] == code(Path(__file__).with_name("reference_grid.py"))
        and result["sampler"] == code(reference.__file__)
        and result["coulomb"] == reference.COULOMB
        and set(meta["records"]) == set(expected)
        and c.digest(path) == meta["arrays"],
        "Grid origin or split changed",
    )
    out = {}
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(expected), "Grid roster")
        for k in expected:
            a = f[k]
            r = meta["records"][k]
            n = r["count"]
            require(
                a.shape == (sum(n), 7)
                and len(n) == 3
                and min(n) > 10
                and np.isfinite(a).all()
                and r["integral"] < 1e-8,
                "Invalid grid array",
            )
            out[k] = tuple(np.split(a, np.cumsum(n)[:-1]))
    return out


def distances(p, x):
    d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(p, x)
    require(d.size > 0 and d.min() > 0.25, "Probe collides with atom")
    return d


def convention(row, x, samples):
    radii = np.array([reference.VDW[z] for z in row["z"]])
    for scale, grid in zip(SHELLS, samples, strict=True):
        d = distances(grid[:, :3], x)
        np.testing.assert_allclose((d / radii).min(1), scale, atol=2e-9, rtol=0)


def observed(row, x, p):
    distances(p, x)
    core = np.asarray(row["core"], float)
    population = core - np.asarray(row["q"])
    width = np.asarray(row["grid"], float)
    require(np.all(population > 0) and np.all(width > 0), "Invalid valence parameters")
    shells = mp.ff.charge.SlaterShells(population[:, None], width[:, None])
    mu, theta = frames.original(row, torch.from_numpy(x))
    moments = mp.ff.charge.AtomicMultipoles(mu.numpy(), theta.numpy())
    grid = mp.ff.charge.EspGrid(p, x, coulomb=reference.COULOMB)
    v, e = grid.site_potential_field(core, shells=shells, moments=moments)
    return np.column_stack((v.sum(1), e.sum(1)))


def design(row, x, p, t):
    distances(p, x)
    grid = mp.ff.charge.EspGrid(p, x, coulomb=reference.COULOMB)
    basis, mask = mp.ff.charge.MultipoleFrames(np.asarray(row["recipe"], np.int64)).basis(x)
    modes = []
    zero = np.zeros(len(x))
    for k in range(5):
        u = np.zeros((len(x), 5))
        u[:, k] = 1.0
        moments = mp.ff.charge.AtomicMultipoles.from_local(u, basis, mask)
        v, e = grid.site_potential_field(zero, moments=moments)
        modes.append(np.concatenate((v[..., None], e), axis=2))
    b = np.stack(modes, axis=-1).transpose(0, 2, 1, 3).reshape(len(p) * 4, -1)
    return (b @ t.reshape(5 * len(x), -1)).reshape(len(p), 4, -1)


def forward(features, components, weights, response):
    """Forward and backward loss operator, never called from the MD loop."""
    latent = (features * weights.index_select(0, components)).sum(1)
    return response @ latent


def deploy(item, stats, w):
    """Raw table via graph-only coefficients. No geometry, grid or labels in this path."""
    from molecular_anchor import graph

    parent, h, eq = item
    row = graph.admissible(parent)
    f = op.features(row, h, stats)
    cols = np.flatnonzero(np.any(f != 0.0, axis=0))
    kinds = np.asarray(row["recipe"])[:, 0]
    modes = sorted(set(j for i in kinds for j in op.LIVE[i]))
    require(
        w.shape == (5, op.WIDTH) and np.isfinite(w).all() and eq.shape == (len(h),),
        "Invalid graph head",
    )
    block = w[np.ix_(modes, cols)]
    correction = np.zeros((len(f), 5))
    correction[:, modes] = f[:, cols] @ block.T
    coeff = np.zeros_like(correction)
    base = np.asarray(row["coeff"])
    for group in set(eq):
        idx = np.flatnonzero(eq == group)
        kind = kinds[idx[0]]
        require(
            all(kinds[idx] == kind) and np.ptp(base[idx], axis=0).max() < 1e-9,
            "Inconsistent equivalent atoms",
        )
        for j in op.LIVE[kind]:
            coeff[idx, j] = base[idx, j] + op.UNIT * correction[idx, j].mean() / op.NORM5[j]
    require(np.isfinite(coeff).all(), "Readout overflow")
    return dict(row, coeff=coeff.tolist()), int(block.size)
