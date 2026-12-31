"""Scaffold resampling with the original per-molecule weights."""

from __future__ import annotations

import numpy as np


def bootstrap(values, keys, seed=137, replicates=4096):
    v = np.array(values, float)
    if (
        v.ndim != 2
        or v.shape[0] != len(keys)
        or not len(keys)
        or v.shape[1] == 0
        or not np.isfinite(v).all()
    ):
        raise ValueError("Expected one finite vector per molecule")
    groups, ix, sizes = np.unique(keys, return_inverse=True, return_counts=True)
    totals = np.zeros((len(groups), v.shape[1]))
    np.add.at(totals, ix, v)
    rng = np.random.default_rng(seed)
    draws = []
    for j in range(0, replicates, 64):
        ids = rng.integers(len(groups), size=(min(64, replicates - j), len(groups)))
        draws.append(totals[ids].sum(1) / sizes[ids].sum(1)[:, None])
    return np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)


def compare(a, b, keys):
    v = np.asarray(a, float) - np.asarray(b, float)
    lo, hi = bootstrap(v, keys)
    return dict(
        delta=v.mean(0).tolist(),
        lower=lo.tolist(),
        upper=hi.tolist(),
        fraction_better=(v < 0).mean(0).tolist(),
        both=bool((hi < 0).all()),
    )
