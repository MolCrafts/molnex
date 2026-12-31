"""Paired grid and rigid derivative diagnostics with the family as the transfer unit."""

from __future__ import annotations

import math

import numpy as np


def stat(reference, model):
    y = np.asarray(reference, dtype=np.float64)
    v = np.asarray(model, dtype=np.float64)
    if y.shape != v.shape or y.size == 0 or not np.isfinite([v, y]).all():
        raise ValueError("Nonfinite or unequal panel")
    e = v - y
    return dict(
        n=int(y.size),
        mae=float(abs(e).mean()),
        bias=float(e.mean()),
        maximum=float(abs(e).max()),
        sign_errors=int(np.count_nonzero(np.sign(v) != np.sign(y))),
    )


def grid(truth, prediction, angles, radii):
    if (
        truth.ndim != 2
        or truth.shape != prediction.shape
        or truth.shape[1] != len(angles) * len(radii)
    ):
        raise ValueError("Grid changed")

    def split(a):
        values = a.reshape(len(a), len(angles), len(radii))
        difference = (
            (values[:, :1] - values[:, 1:])
            if len(angles) == 2
            else (values[:, -1:] - values[:, :-1])
        )
        return values, difference

    a, x = split(truth)
    b, y = split(prediction)
    return dict(
        energy=stat(a, b),
        direction=stat(x, y),
        angles={str(k): stat(a[:, j], b[:, j]) for j, k in enumerate(angles)},
        radius={
            str(k): dict(
                energy=stat(a[:, :, j], b[:, :, j]), direction=stat(x[:, :, j], y[:, :, j])
            )
            for j, k in enumerate(radii)
        },
    )


def project(x, f, n):
    if (
        f.shape != x.shape
        or len(x) != 39
        or not 1 < n < x.shape[1]
        or not np.isfinite([x, f]).all()
    ):
        raise ValueError("Invalid force set")
    # Positive theta rotates the left molecule by minus theta about the origin (the X site).
    moment = -np.cross(x[30, :n], f[30, :n]).sum(0)[2]
    return np.array([f[30, n:, 0].sum(), moment])


def derivative(y):
    if y.ndim != 2 or y.shape[1] != 39:
        raise ValueError("Missing held-out stencil")
    r = 0.01
    h = math.pi / 360
    small = np.column_stack([(y[:, 31] - y[:, 32]) / (2 * r), (y[:, 35] - y[:, 36]) / (2 * h)])
    large = np.column_stack([(y[:, 33] - y[:, 34]) / (4 * r), (y[:, 37] - y[:, 38]) / (4 * h)])
    return np.stack([small, large, (4 * small - large) / 3], axis=1)


def compare(y, u, f=None):
    old = grid(y[:, :10], u[:, :10], (180, 130), (2.5, 2.9, 3.3, 3.9, 5.0))
    if u.shape[1] == 10:
        if f is not None:
            raise ValueError("No derivative for the partial grid")
        return dict(old=old)
    new = grid(y[:, 10:30], u[:, 10:30], (100, 115, 145, 160, 170), (2.7, 3.1, 3.6, 4.4))
    score = sum(0.5 * g["energy"]["mae"] + 0.125 * g["direction"]["mae"] for g in (old, new))
    if u.shape[1] == 30 and y.shape[1] == 30:
        return dict(old=old, new=new, score=score)
    if u.shape != y.shape or f is None or f.shape != (len(y), 2):
        raise ValueError("Incomplete derivative prediction")
    qm = derivative(y)
    model = derivative(u)
    keys = ("fine", "coarse", "extrapolated")
    data = {}
    for i, name in enumerate(("radial", "angular")):
        data[name] = dict(
            difference={k: stat(qm[:, j, i], model[:, j, i]) for j, k in enumerate(keys)},
            projection={k: stat(model[:, j, i], f[:, i]) for j, k in enumerate(keys)},
            force_against_qm=stat(qm[:, 0, i], f[:, i]),
            qm_sensitivity=stat(qm[:, 0, i], qm[:, 1, i]),
            model_sensitivity=stat(model[:, 0, i], model[:, 1, i]),
        )
    return dict(old=old, new=new, score=score, center=stat(y[:, 30], u[:, 30]), **data)


def by_group(rows, truth, predictions, projections):
    if (
        len(rows) != 16
        or len({r["key"] for r in rows}) != 16
        or truth.shape != (16, 39)
        or any(r["role"] != "confirm" for r in rows)
    ):
        raise ValueError("Incomplete confirmation")
    masks = dict(all=np.ones(len(rows), bool))
    for k, keys in (("element", ("Br", "I")), ("family", (4, 8))):
        for v in keys:
            m = np.array([r[k] == v for r in rows])
            if m.sum() != 8:
                raise ValueError("Wrong subgroup")
            masks[str(v)] = m
    return {
        name: {
            k: compare(truth[m], v[m], projections[k][m] if k in projections else None)
            for k, v in predictions.items()
        }
        for name, m in masks.items()
    }


def decision(result, arm):
    def lower(ours, base):
        return ours["score"] <= 0.8 * base["score"] and all(
            ours[g][t]["mae"] < base[g][t]["mae"]
            for g in ("old", "new")
            for t in ("energy", "direction")
        )

    improvements = {f: lower(result[f][arm], result[f]["p2"]) for f in ("4", "8")}
    checks = {}
    main = result["all"]
    for k in ("radial", "angular"):
        checks[k] = all(
            main[arm][k]["difference"][m]["mae"] < main["p2"][k]["difference"][m]["mae"]
            for m in ("fine", "coarse")
        )
    passed = all(improvements.values())
    return dict(
        family=improvements,
        derivatives=checks,
        energy_passed=passed,
        joint_passed=passed and all(checks.values()),
    )
