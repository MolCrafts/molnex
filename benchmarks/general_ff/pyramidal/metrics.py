"""Held-scaffold diagnostics for a missing NH2 vector component, with compensation checks."""

from __future__ import annotations

import numpy as np

from field_response import common as c
from planar_roles.score import paired
from pyramidal import readout as m
from reference import DEBYE

NAMES = ("out_eA", "nitrogen_eA", "molecular_D", "esp16", "esp20")
METHODS = ("R1", *m.METHODS, "exact")
SEED = 117137


def evaluate(row, pred):
    y = np.asarray(row["y"])
    n = np.asarray(row["normal"])
    dip = np.asarray(row["dipole"])
    g = np.asarray(row["grams"])
    q = DEBYE * np.asarray(row["q_part"])
    mu = DEBYE * np.asarray(row["mu_part"])
    np.testing.assert_allclose((dip * n).sum(1), -y, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose((n * n).sum(1), np.ones(len(y)), rtol=0.0, atol=1.0e-12)
    c.require(
        pred.shape == (len(METHODS), len(y))
        and np.array_equal(pred[0], np.zeros_like(y))
        and np.array_equal(pred[-1], y)
        and g.shape == (2, len(y) + 1, len(y) + 1),
        "Unrecognized predictions",
    )
    vec = np.column_stack([np.ones(len(pred)), pred])
    sq = np.einsum("mi,kij,mj->mk", vec, g, vec)
    c.require(sq.min() > -1.0e-9 and np.isfinite(sq).all(), "Invalid surface residual")
    field = np.sqrt(np.maximum(sq, 0.0))
    updates = pred[:, :, None] * n[None, :, :]
    atom = np.linalg.norm(dip[None, :, :] + updates, axis=2).mean(axis=1)
    c.require(atom[-1] <= atom.min() + 1.0e-12, "Projection did not minimize the local vector")
    add = DEBYE * updates.sum(1)
    molecule = np.linalg.norm(q + mu + add, axis=1)
    out = np.column_stack([abs(pred - y).mean(1), atom, molecule, field])
    c.require(np.isfinite(out).all(), "Bad metric")
    # Decompose the squared molecular dipole error in D^2. The second term
    # includes all original R1 atomic dipoles, even the missing component.
    cross = np.column_stack([2 * (add @ q), 2 * (add @ mu), (add * add).sum(1)])
    np.testing.assert_allclose(
        cross.sum(1), molecule**2 - molecule[0] ** 2, rtol=1.0e-10, atol=1.0e-11
    )
    return out, cross


def values(data, models):
    gamma = np.stack([m.infer(models[k], k, data.family, data.state) for k in m.METHODS])
    prediction = np.vstack([np.zeros_like(data.y), gamma * data.t, data.y])
    errors = []
    contributions = []
    tmax = []
    offset = 0
    for row in data.rows:
        size = len(row["y"])
        a, b = evaluate(row, prediction[:, offset : offset + size])
        errors.append(a)
        contributions.append(b)
        tmax.append(np.max(abs(data.t[offset : offset + size])))
        offset += size
    c.require(offset == len(data.y), "Incomplete series")
    return np.stack(errors), np.stack(contributions), np.array(tmax), gamma


def assess(x, terms, chosen, rng):
    idx = METHODS.index(chosen)
    avg = x.mean(0)
    delta = x[:, idx] - x[:, 0]
    ci = paired(delta, rng)
    high = np.array(ci["high"])
    low = np.array(ci["low"])
    enough = len(x) >= 30
    signal = enough and bool(
        avg[idx, 0] <= 0.5 * avg[0, 0] and avg[idx, 1] <= 0.8 * avg[0, 1] and (high[:2] < 0).all()
    )
    harm = bool((low[2:] > 0).any())
    downstream = bool(((avg[idx, 2:] <= 0.9 * avg[0, 2:]) & (high[2:] < 0)).any())
    return dict(
        n=len(x),
        enough=enough,
        mean=avg.tolist(),
        p95=np.percentile(x, 95, axis=0).tolist(),
        paired=ci,
        improve=(delta < 0).sum(0).tolist(),
        cross=terms.mean(0).tolist(),
        signal=signal,
        harm=harm,
        downstream=downstream,
        transfer=signal and not harm and downstream,
    )


def by_family(data, models, chosen):
    errors, terms, height, gamma = values(data, models)
    rng = np.random.default_rng(SEED)
    report = {}
    for j, k in enumerate(m.FAMILIES):
        sel = np.array([r["kind"] == k for r in data.rows])
        mask = data.family == j
        gs = gamma[m.METHODS.index(chosen), mask]
        detail = dict(
            sites=int(mask.sum()),
            correlation=float(np.corrcoef(data.t[mask], data.y[mask])[0, 1]),
            abs_height=float(np.mean(abs(data.t[mask]))),
            clips=int((abs(gs) >= m.LIMIT).sum()),
            coefficients=np.percentile(gs, [0, 10, 50, 90, 100]).tolist(),
        )
        for subkey, select in [("all", sel), ("raised", sel & (height >= 0.1))]:
            detail[subkey] = (
                assess(errors[select], terms[select], chosen, rng) if select.any() else dict(n=0)
            )
        report[k] = detail
    return report
