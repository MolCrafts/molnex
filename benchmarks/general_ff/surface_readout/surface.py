"""Post-lock, molecule-balanced source evaluation and local reachability audit."""

from __future__ import annotations

import numpy as np

from field_response.common import require
from molecular_anchor import data
from molecular_anchor import evaluate as old
from molecular_anchor import operator as op
from surface_readout import grid, linear
from symmetry_filter.smooth import TAU

OBSERVATIONS = ("V", "VE", "JF", "M")
BASES = ("parent", "reduced", "direct", "projected", "smooth")
CANDIDATES = (*BASES, *linear.MODES)
SCORES = (*CANDIDATES, "teacher")


def rank(a):
    sp = np.linalg.svd(a, compute_uv=False)
    return dict(
        dof=a.shape[1],
        rank=int((sp > sp[0] * op.RTOL).sum()),
        strong=int((sp >= TAU).sum()),
        effective=float(np.sum(sp**2 / (sp**2 + TAU**2))),
        condition=float(sp[0] / sp[-1]) if sp[-1] > 0 else None,
        minimum=float(sp[-1]),
    )


def probe_system(parts, scale):
    # Compare per-graph normalized observation blocks, without weighting one
    # molecule by its number of sites or grid points.
    systems = {}
    for key in OBSERVATIONS:
        if key in ("VE", "JF"):
            m = linear.joint(parts, scale, "F" if key == "VE" else key)
        else:
            indices = (0, 2) if key == "V" else (4, 5)
            m = np.vstack(
                [
                    np.column_stack((a, b)) / (scale[i] * np.sqrt(2 * n))
                    for i in indices
                    for a, b, n in [parts[i]]
                ]
            )
        systems[key] = m
    diagnostics = {k: rank(m[:, :-1]) for k, m in systems.items()}
    m = systems["JF"]
    a = m[:, :-1]
    y = m[:, -1]
    t = np.linalg.solve(a.T @ a + TAU**2 * np.eye(a.shape[1]), a.T @ y)
    error = np.linalg.norm(a @ t - y)
    require(
        error <= np.linalg.norm(y) + 1.0e-10
        and np.linalg.norm(t) <= (0.5 / TAU) * np.linalg.norm(y) + 1.0e-8,
        "Failed local projection",
    )
    return t, diagnostics


def rows(item, sm, candidates, prior, bounded, samples, truth, scale):
    parent, x, _, _ = item
    parts = linear.components(item, samples, sm, truth)
    oracle, info = probe_system(parts, scale)
    coeff = dict(
        parent=parent["coeff"],
        reduced=sm.base,
        **prior["coefficients"],
        smooth=bounded["coeff"],
        teacher=sm.emit(oracle),
    )
    coeff.update({k: r["coeff"] for k, r in candidates.items()})
    target = data.target(truth)
    out = {}
    for name in SCORES:
        row = dict(parent, coeff=np.asarray(coeff[name]).tolist())
        moment = op.measured(row, x)
        if name in candidates:
            np.testing.assert_allclose(moment, candidates[name]["moments"], atol=1e-10, rtol=0)
        fields = []
        for arr in samples:
            diff = grid.observed(row, x, arr[:, :3]) - arr[:, 3:]
            square = np.mean(diff**2, axis=0)
            fields.extend((float(np.sqrt(square[0])), float(np.sqrt(square[1:].sum()))))
        out[name] = dict(error=(moment - target).tolist(), grid=fields)
    return out, info, float(np.linalg.norm(oracle))


def summary(entries):
    labels = ("near_v", "near_e", "middle_v", "middle_e", "far_v", "far_e")
    agg = {}
    for k in SCORES:
        v = np.asarray([r["methods"][k]["grid"] for r in entries])
        moments = old.norm(np.asarray([r["methods"][k]["error"] for r in entries]))
        agg[k] = dict(**moments, **{label: old.dist(v[:, i]) for i, label in enumerate(labels)})
    observation = {}
    for k in OBSERVATIONS:
        items = [r["observability"][k] for r in entries]
        values = {
            v: old.dist([r[v] for r in items if r[v] is not None])
            for v in items[0]
            if any(r[v] is not None for r in items)
        }
        values.update(
            full=sum(r["rank"] == r["dof"] for r in items),
            all_above_tau=sum(r["strong"] == r["dof"] for r in items),
        )
        observation[k] = values
    return dict(
        graphs=len(entries),
        methods=agg,
        observability=observation,
        teacher_norm=old.dist([r["teacher"] for r in entries]),
    )
