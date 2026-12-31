"""Pair cancellation and subset closure for one rigid trimer."""

from __future__ import annotations

import numpy as np

from rank_three import design

TOL = 5e-5


def energy(parts, mode):
    if set(parts) != set(design.LABELS):
        raise ValueError("Missing a trimer subset")
    values = np.asarray([parts[k]["terms"] for k in design.LABELS])
    total = np.asarray([parts[k]["interaction"] for k in design.LABELS])
    if (
        values.shape != (4, 3)
        or total.shape != (4,)
        or not np.isfinite(values).all()
        or not np.isfinite(total).all()
    ):
        raise ValueError("Nonfinite or missing native terms")
    np.testing.assert_allclose(total, values.sum(1), atol=1e-8, rtol=0.0)
    delta = values[0] - values[1:].sum(0)
    nonadditive = float(total[0] - total[1:].sum())
    if (
        abs(delta[0]) > TOL
        or abs(delta[2]) > TOL
        or abs(nonadditive - delta[1]) > TOL
        or (mode.startswith("S") and np.any(values[:, 1]))
        or (mode in design.PURE and np.any(values[:, 2]))
    ):
        raise ValueError("Rigid cancellation or polarization error")
    return dict(
        two=float(total[1:].sum()),
        total=float(total[0]),
        nonadditive=nonadditive,
        permanent=float(delta[0]),
        induction=float(delta[1]),
        overlay=float(delta[2]),
    )


def parity(record, name):
    if set(record) != set(design.LABELS):
        raise ValueError("Unexpected subsets")
    main = record["abc"]["monomers"]
    for key, ij in {"ab": (0, 1), "bc": (1, 2), "ca": (2, 0)}.items():
        for index, graph in zip(ij, record[key]["monomers"], strict=True):
            if main[index] != graph:
                raise ValueError(
                    "Subset has different permanent sites, polarizabilities or positions"
                )
    return energy(record, name)
