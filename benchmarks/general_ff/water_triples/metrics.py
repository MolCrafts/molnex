"""Paired frame bootstrap and the pre-registered two-outcome criterion for 92."""

from __future__ import annotations

import numpy as np

from field_response.common import require
from local_readout.design import ARMS
from water_triples.geometry import SEEDS, STEPS

CONTRASTS = (
    ("joint", "base"),
    ("moment", "base"),
    ("uniform", "moment"),
    ("local", "uniform"),
    ("joint", "local"),
)
OUTCOMES = ("leading", "full")
DRAWS = 4096
RNG = 137


def summary(errors):
    require(
        errors.shape == (48, 2) and np.isfinite(errors).all(), "Expected both targets of 48 trimers"
    )
    e = abs(errors)
    return dict(
        mae=e.mean(0).tolist(),
        rmse=np.sqrt((errors**2).mean(0)).tolist(),
        bias=errors.mean(0).tolist(),
        median=np.median(e, axis=0).tolist(),
        p95=np.percentile(e, 95, axis=0).tolist(),
        maximum=e.max(0).tolist(),
        seeds=e.reshape(len(SEEDS), -1, 2).mean(1).tolist(),
    )


def difference(x, draws):
    require(
        x.shape == (48, 2)
        and draws.shape == (DRAWS, len(SEEDS), len(STEPS))
        and np.isfinite(x).all()
        and draws.min() >= 0
        and draws.max() < len(STEPS),
        "Invalid resampling input",
    )
    # Two triplets sampled from one frame are never separated.
    frame = x.reshape(len(SEEDS), len(STEPS), 2, 2).mean(2)
    resampled = frame[np.arange(len(SEEDS))[None, :, None], draws].mean((1, 2))
    lo, hi = np.percentile(resampled, [2.5, 97.5], axis=0)
    return dict(
        mean=x.mean(0).tolist(),
        improved=(x < 0).sum(0).tolist(),
        seeds=frame.mean(1).tolist(),
        lower=lo.tolist(),
        upper=hi.tolist(),
    )


def decision(primary, base):
    baseline = np.asarray(base["mae"])
    require(np.isfinite(baseline).all() and np.all(baseline > 0), "Zero reference baseline")
    gain = -np.asarray(primary["mean"]) / baseline
    magnitude = gain >= 0.10
    same = (np.asarray(primary["seeds"]) < 0).all(0)
    upper = np.asarray(primary["upper"]) < 0
    outcomes = magnitude & same & upper
    return dict(
        relative_reduction=gain.tolist(),
        magnitude=magnitude.tolist(),
        consistent=same.tolist(),
        interval=upper.tolist(),
        outcomes=outcomes.tolist(),
        passed=bool(outcomes.all()),
    )


def describe(y, values):
    require(
        set(values) == set(ARMS)
        and y.shape == (48, 2)
        and all(v.shape == y.shape for v in values.values()),
        "Unpaired predictions",
    )
    errors = {k: v - y for k, v in values.items()}
    result = {k: summary(e) for k, e in errors.items()}
    rng = np.random.default_rng(RNG)
    idx = rng.integers(0, len(STEPS), size=(DRAWS, len(SEEDS), len(STEPS)))
    contrasts = {
        left + "-" + right: difference(abs(errors[left]) - abs(errors[right]), idx)
        for left, right in CONTRASTS
    }
    gate = decision(contrasts["joint-base"], result["base"])
    return dict(
        scores=result,
        contrasts=contrasts,
        primary=gate,
        seed=RNG,
        draws=DRAWS,
        names=list(OUTCOMES),
        seeds=list(SEEDS),
        units="kcal/mol",
    )
