"""Pose-specific and shared-table minima from raw electrostatic measurements."""

from __future__ import annotations

import numpy as np

from multiframe.floor import DIP, projection
from multiframe.moments import operators
from reference import DEBYE

PROTOCOL = "78c6d581aaa07c0ea05d55e2e3d2f9cb7cc25429fae9bfec9fc84c86c80fd41a"
NAMES = ("esp", "dipole", "combined")
COLUMNS = ("min_first", "min_second", "per_pose", "one_table", "b8m", "r1", "m24")


def targets(row, points, reference):
    grid, xyz = operators(row, points["1.6"])
    phi = grid.charge_design
    n = len(phi) ** 0.5
    p = phi / n
    value = reference["1.6"] / n
    moment = reference["dipole"] * DEBYE
    return [(p, value), (xyz.T, moment), (np.vstack((p, xyz.T * DIP)), np.r_[value, DIP * moment])]


def solve(x, y, z, net):
    q = np.full(x.shape[1], net / x.shape[1])
    design = x @ z
    b = y - x @ q
    coeff = np.linalg.lstsq(design, b, rcond=None)[0]
    fit = q + z @ coeff
    error = x @ fit - y
    residual = np.linalg.norm(design.T @ error) / (1.0 + np.linalg.norm(design) * np.linalg.norm(b))
    if abs(fit.sum() - net) > 1e-8 or residual > 1e-8 or not np.isfinite(error).all():
        raise ValueError("Unstable constrained least squares")
    return float(error @ error), float(residual), float(abs(fit).max())


def compare(row, first, second, table, scores):
    z = projection(np.array(row["graph"]["equivalent"]))
    net = row["net"]
    q = np.stack([table[k] for k in COLUMNS[4:]])
    metrics = {}
    worst = largest = 0.0
    for tag, (a, y), (b, v) in zip(NAMES, first, second, strict=True):
        matrix = np.vstack([a, b])
        target = np.r_[y, v]
        raw = []
        for x, r in ((a, y), (b, v), (matrix, target)):
            value, stationary, size = solve(x, r, z, net)
            worst = max(worst, stationary)
            largest = max(largest, size)
            raw.append(value)
        cost = np.sum((q @ matrix.T - target) ** 2, axis=1) / 2
        if raw[0] + raw[1] > raw[2] + 1.0e-7 or raw[2] * 0.5 > cost.min() + 1.0e-7:
            raise ValueError("Shared-table floor check failed")
        if tag != "combined":
            k = NAMES.index(tag)
            verify = [np.mean([p[method][k] ** 2 for p in scores]) for method in COLUMNS[4:]]
            np.testing.assert_allclose(cost, verify, atol=1.0e-9, rtol=1.0e-12)
        metrics[tag] = np.sqrt(
            [raw[0], raw[1], 0.5 * (raw[0] + raw[1]), 0.5 * raw[2], *cost]
        ).tolist()
    return dict(metrics=metrics, stationarity=worst, maximum_q=largest)


def summary(values):
    arrays = {k: np.array([v["metrics"][k] for v in values]) for k in NAMES}
    return dict(
        n=len(values),
        columns=COLUMNS,
        mean_rms={k: v.mean(0).tolist() for k, v in arrays.items()},
        mean_square={k: np.mean(v * v, axis=0).tolist() for k, v in arrays.items()},
        stationarity=max(v["stationarity"] for v in values),
        maximum_q=max(v["maximum_q"] for v in values),
    )
