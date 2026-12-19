"""Pair-balanced scalar or vector errors and sensitivity to repeated monomers."""

from __future__ import annotations

import numpy as np

from compare.contact_stats import intervals
from nonbonded.results import describe, pair_columns

SAMPLES = 4096
SEED = 137


def endpoint(matrix, names):
    """Resample identities once, including squared multiplicity for a self-pair."""
    lut, flat = np.unique(np.asarray(names).ravel(), return_inverse=True)
    u = flat.reshape(-1, 2)
    if len(lut) < 2 or len(u) != len(matrix):
        raise ValueError("Missing endpoints")
    rng = np.random.default_rng(SEED)
    c = rng.multinomial(len(lut), np.full(len(lut), 1.0 / len(lut)), size=SAMPLES)
    out = []
    for j in range(0, SAMPLES, 32):
        w = c[j : j + 32, u[:, 0]] * c[j : j + 32, u[:, 1]]
        z = w.sum(1)
        if np.any(z <= 0):
            raise ValueError("Empty endpoint draw")
        out.append((w @ matrix) / z[:, None])
    return np.quantile(np.concatenate(out), [0.025, 0.975], axis=0)


def paired(values, tests, desc, sensitivity):
    contrasts = [(a, b) for a, b in tests if a in values and b in values]
    if not contrasts:
        return {}
    delta = np.stack([values[a][:, :2] - values[b][:, :2] for a, b in contrasts], axis=1)
    q = len(delta)
    if q != len(desc):
        raise ValueError("Different resampling units")
    ci = {}
    if sensitivity is not None and q > 1:
        names = [(r["first"], r["second"]) for r in desc]
        templates = [
            dict(index=i if sensitivity == "roles" else -1, left=l, right=r)
            for i, (l, r) in enumerate(names)
        ]
        matrix = delta.reshape(q, -1)
        ci = intervals(matrix, templates)
        if sensitivity == "monomers":
            ci["monomers"] = endpoint(matrix, names)
        elif sensitivity not in ("pairs", "roles"):
            raise ValueError("Unexpected resampling type")
    out = {}
    for j, (a, b) in enumerate(contrasts):
        x = delta[:, j]
        metric = dict(delta=x.mean(0).tolist(), better=(x < 0).mean(0).tolist())
        for k, draw in ci.items():
            lo, hi = draw[:, 2 * j : 2 * j + 2]
            metric[k] = dict(lower=lo.tolist(), upper=hi.tolist(), both=bool(np.all(hi < 0)))
        out[a + "-" + b] = metric
    return out


def aggregate(errors, ids, mask, desc, tests=(), sensitivity=None):
    if not np.any(mask):
        return None
    p = ids[mask]
    used = np.unique(p)
    rows = [desc[j] for j in used]
    if len({r["pair"] for r in rows}) != len(rows):
        raise ValueError("Multiple entries for the same dimer")
    scores, by_pair = {}, {}
    for k, z in errors.items():
        residual = z[mask]
        if residual.ndim == 2 and residual.shape[1] == 3:
            residual = np.linalg.norm(residual, axis=1)
            vector = True
        elif residual.ndim == 1:
            vector = False
        else:
            raise ValueError("Unexpected residual shape")
        if not np.isfinite(residual).all():
            raise ValueError("Nonfinite " + k)
        by_pair[k] = pair_columns(residual, p)
        metric = describe(residual, by_pair[k])
        if vector:
            metric.pop("pair_bias")
            metric.pop("pooled_bias")
            metric["axis_bias"] = z[mask].mean(0).tolist()
            metric["xyz_rmse"] = float(np.sqrt(np.mean(z[mask] ** 2)))
        scores[k] = metric
    return dict(
        rows=len(p),
        pairs=len(used),
        metrics=scores,
        paired=paired(by_pair, tests, rows, sensitivity),
    )
