"""Pair-balanced errors. The first coordinate is energy and the second is rigid force."""

from __future__ import annotations

import numpy as np

from generalization.paired import SAMPLES, SEED, endpoint
from rank_validation.native import SUITES

MODELS = (*SUITES["30A"], *SUITES["60A"], "ff", "pol")
PRIMARY = ("p60r2", "p30r0")
CONTRASTS = (
    PRIMARY,
    ("p60r2", "p30r2"),
    ("s60r2", "s30r0"),
    ("s60r2", "s30r2"),
    ("p30r2", "p30r0"),
    ("p60r2", "s60r2"),
    ("s30r2", "s30r0"),
    ("p30r0", "s30r0"),
    *((a, b) for a in ("p60r2", "p30r0", "p30r2", "s60r2") for b in ("ff", "pol")),
    ("ff", "pol"),
)


def checked(array, shape):
    if not isinstance(array, np.ndarray) or array.shape != shape or not np.isfinite(array).all():
        raise ValueError("Expected complete finite measurements")


def errors(values, models=MODELS):
    e, f = values["energy"], values["force"]
    if e.ndim != 2 or e.shape[0] == 0 or e.shape[1] != 3:
        raise ValueError("Expected three frames per unique pair")
    shape = e.shape
    checked(e, shape)
    checked(f, (*shape, 3))
    output = {}
    for name in models:
        energy, force = values[name], values["f_" + name]
        checked(energy, shape)
        checked(force, (*shape, 3))
        error = energy - e
        norm = np.linalg.norm(force - f, axis=-1)
        output[name] = np.stack((np.abs(error), norm), axis=-1)
    return output


def resample(matrix, names, *, sensitivity):
    """Draw matched pairs in groups of three. Never bootstrap individual frames."""
    count = len(matrix)
    if count < 2 or matrix.ndim != 2 or not np.isfinite(matrix).all() or len(names) != count:
        raise ValueError("Invalid contrast data")
    if SAMPLES != 4096 or SEED != 137:
        raise ValueError("Different bootstrap specifications")
    rng = np.random.default_rng(SEED)
    draws = []
    for start in range(0, SAMPLES, 128):
        ids = rng.integers(0, count, (min(SAMPLES - start, 128), count))
        draws.append(matrix[ids].mean(1))
    ci = {"pairs": np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)}
    if sensitivity:
        ci["endpoints"] = endpoint(matrix, names)
    return ci


def compare(means, names, *, sensitivity, contrasts=CONTRASTS):
    vals = np.stack([means[a] - means[b] for a, b in contrasts], axis=1)
    checked(vals, (len(names), len(contrasts), 2))
    bands = resample(vals.reshape(len(names), -1), names, sensitivity=sensitivity)
    report = {}
    for j, (a, b) in enumerate(contrasts):
        y = vals[:, j]
        test = dict(left=a, right=b, mean=y.mean(0).tolist(), better=(y < 0).mean(0).tolist())
        for k, band in bands.items():
            lo, hi = band[:, 2 * j : 2 * j + 2]
            test[k] = dict(lower=lo.tolist(), upper=hi.tolist(), both=bool(np.all(hi < 0)))
        report[a + "-" + b] = test
    return report


def subsets(rows):
    if len(rows) != 512 or len({r["pair"] for r in rows}) != len(rows):
        raise ValueError("Incomplete design")
    n = np.arange(len(rows))
    layers = [
        ("all", slice(None)),
        ("near", slice(0, 1)),
        ("mid", slice(1, 2)),
        ("far", slice(2, 3)),
    ]
    groups = [("all", n)]
    for name, key, counts in (
        ("seen", "seen", {0: 128, 1: 192, 2: 192}),
        ("species", "category", {"P": 128, "S": 96, "halogen": 96, "light": 192}),
    ):
        for tag, total in counts.items():
            ids = np.flatnonzero([r[key] == tag for r in rows])
            if len(ids) != total:
                raise ValueError(("Changed stratum", key, tag))
            groups.append((name + "_" + str(tag), ids))
    for group, ids in groups:
        for layer, slot in layers:
            yield group, layer, ids, slot


def score(values, rows):
    err = errors(values)
    tables = {}
    for group, layer, ids, slot in subsets(rows):
        full = group == "all" and layer == "all"
        metrics = {}
        means = {}
        for name, matrix in err.items():
            z = matrix[ids, slot, :]
            means[name] = z.mean(1)
            y = values["energy"][ids, slot]
            pred = values[name][ids, slot]
            scores = dict(
                mean=means[name].mean(0).tolist(),
                pair_rmse=np.sqrt((z * z).mean(1)).mean(0).tolist(),
                p95=np.percentile(z, 95, axis=(0, 1)).tolist(),
                maximum=z.max(axis=(0, 1)).tolist(),
                median=np.median(z, axis=(0, 1)).tolist(),
                bias=float((pred - y).mean()),
                sign_changes=int(np.sum(y * pred < 0)),
            )
            metrics[name] = scores
        names = [(rows[k]["left"], rows[k]["right"]) for k in ids]
        contrasts = compare(means, names, sensitivity=full)
        part = values["energy"][ids, slot]
        table = dict(
            pairs=len(ids),
            frames=part.size,
            unique=len(set(np.ravel(names))),
            truth=dict(
                energy_abs=float(abs(part).mean()),
                force_norm=float(np.linalg.norm(values["force"][ids, slot], axis=-1).mean()),
            ),
            metrics=metrics,
            contrasts=contrasts,
        )
        tables.setdefault(group, {})[layer] = table
    critical = tables["all"]["all"]["contrasts"]["-".join(PRIMARY)]
    passed = critical["pairs"]["both"] and critical["endpoints"]["both"]
    return dict(
        tables=tables,
        order=["energy", "force"],
        samples=SAMPLES,
        seed=SEED,
        primary="-".join(PRIMARY),
        preferred=bool(passed),
    )
