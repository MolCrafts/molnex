"""Reuse parent features once and evaluate only the correction on each conformer."""

from __future__ import annotations

import numpy as np
import torch

from consensus.coordinates import SEEDS
from consensus.project import kkt, objective, solve


def profile(positions):
    if tuple(r["seed"] for r in positions) != SEEDS or any(
        (r["reason"] is None) != (r["x"] is not None) for r in positions
    ):
        raise ValueError("Incorrect ensemble provenance")
    return [r for r in positions if r["x"] is not None]


@torch.inference_mode()
def evaluate(model, g, positions, *, verify=False):
    valid = profile(positions)
    h, q0 = model.features(g, True)
    plain = q0.numpy().copy()
    eq = g["equivalent"].numpy()
    values = {"b8m": plain, "first": plain, "mean8": plain, "c8": plain}
    tested = []
    error = 0.0
    for entry in valid:
        current = dict(g, x=torch.tensor(entry["x"], dtype=torch.double))
        q = model.adapter(current, h, q0)
        if verify:
            ref, parent = model(current, reference=True)
            error = max(error, float(abs(ref - q).max()), float(abs(parent - q0).max()))
        tested.append(q.numpy().copy())
        if entry["seed"] == SEEDS[0]:
            values["first"] = tested[-1]
    n = len(valid)
    details = dict(
        views=n,
        fallback=n < 2,
        first_fallback=positions[0]["x"] is None,
        feature_error=error,
        kkt_error=0.0,
    )
    if n >= 2:
        x = np.array([r["x"] for r in valid])
        charges = np.array(tested)
        values["mean8"] = charges.mean(0)
        values["c8"] = solve(plain, charges, x, eq)
        costs = {k: objective(v, plain, charges, x) for k, v in values.items()}
        if costs["c8"] > min(costs.values()) + 1e-9:
            raise ValueError("Alternative beats quadratic minimum")
        if verify:
            alt = kkt(plain, charges, x, eq)
            details["kkt_error"] = float(abs(alt - values["c8"]).max())
        details["costs"] = costs
        details["rms_disagreement"] = float(charges.var(0).mean() ** 0.5)
    q = np.array(list(values.values()))
    ties = eq[None, :] == eq[:, None]
    details["drift"] = float(abs(q.sum(1) - float(g["formal"].sum())).max())
    details["tied"] = float(abs(q[:, :, None] - q[:, None, :])[:, ties].max())
    if (
        not np.isfinite(q).all()
        or max(details[k] for k in ("kkt_error", "tied", "feature_error", "drift")) > 1e-10
    ):
        raise ValueError("Incorrect static charges")
    return values, details
