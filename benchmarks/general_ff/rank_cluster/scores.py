"""Paired SHEF summaries on the common set of mapped geometries, in kcal/mol."""

from __future__ import annotations

import numpy as np

from compare.contact_stats import intervals


def summarize(values, target):
    delta = values - target
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite comparison")
    return dict(
        mae=float(abs(delta).mean()),
        bias=float(delta.mean()),
        rmse=float(np.sqrt((delta**2).mean())),
        median=float(np.median(abs(delta))),
        p95=float(np.quantile(abs(delta), 0.95)),
        maximum=float(abs(delta).max()),
        wrong=int(np.sum((values >= 0) != (target >= 0))),
        positive=int((delta > 0).sum()),
        n=len(values),
    )


def compare(rows, keys, target, contrasts):
    truth = np.asarray([r[target] for r in rows])
    vectors = {
        k: np.asarray([r[k] for r in rows], float)
        for k in keys
        if all(r[k] is not None for r in rows)
    }
    if len({r["number"] for r in rows}) != len(rows):
        raise ValueError("Repeated geometry")
    scores = {k: summarize(v, truth) for k, v in vectors.items()}
    error = {k: abs(v - truth) for k, v in vectors.items()}
    deltas = {
        a + "-" + b: error[a] - error[b] for a, b in contrasts if a in vectors and b in vectors
    }
    matrix = np.stack(list(deltas.values()), axis=1)
    terms = [dict(index=i, left=r["donor"], right=r["acceptor"]) for i, r in enumerate(rows)]
    bands = intervals(matrix, terms)
    change = {}
    for j, (name, d) in enumerate(deltas.items()):
        change[name] = dict(
            delta=float(d.mean()),
            improved=int((d < -1.0e-9).sum()),
            worse=int((d > 1.0e-9).sum()),
            **{k: b[:, j].tolist() for k, b in bands.items()},
        )
    return dict(scores=scores, paired=change)


def groups(rows):
    def group(data):
        el = compare(
            data,
            ("a0", "a1", "a2", "b0", "b1", "b2"),
            "coulomb",
            [(k + str(i), k + str(j)) for k in "ab" for i, j in ((2, 0), (1, 0), (2, 1))]
            + [("b" + str(i), "a" + str(i)) for i in range(3)],
        )
        comparisons = [(k + str(i), k + str(j)) for k in "sp" for i, j in ((2, 0), (1, 0), (2, 1))]
        comparisons.extend(("p" + str(i), "s" + str(i)) for i in range(3))
        comparisons.extend(
            (k + str(i), model) for k in "sp" for i in range(3) for model in ("ff", "pol")
        )
        totals = compare(
            data, ("s0", "s1", "s2", "p0", "p1", "p2", "ff", "pol"), "total", comparisons
        )
        return dict(n=len(data), permanent=el, interaction=totals)

    sets = {
        "all": rows,
        "common": [r for r in rows if r["pol"] is not None],
        "missing": [r for r in rows if r["pol"] is None],
        "unseen": [r for r in rows if not r["seen"]],
        "previous": [r for r in rows if r["legacy"]],
        "extended": [r for r in rows if not r["legacy"]],
    }
    if [len(v) for v in sets.values()] != [514, 296, 218, 57, 68, 446]:
        raise ValueError("Unexpected coverage")
    for label in ("Cl", "Br", "I", "S", "P"):
        sets[label] = [r for r in rows if r["label"] == label]
    for diameter in range(2, 7):
        sets["diameter" + str(diameter)] = [r for r in rows if r["diameter"] == diameter]
    return {k: group(v) for k, v in sets.items()}
