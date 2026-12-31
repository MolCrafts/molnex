"""Invariance of native-axis request policies and original graph moments."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    folder = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for child in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "periodic",
        "matched",
        "medium",
        "",
    ):
        monkeypatch.syspath_prepend(str(folder / child))
    return importlib.import_module


@pytest.mark.parametrize(
    "rule,refs,n,expected",
    [(4, [1, 2, 3], 4, "z"), (7, [1, 2], 3, "none"), (6, [1, 2, 3], 4, "none")],
)
@pytest.mark.parametrize("second", [False, True])
def test_live_operator_does_not_depend_on_tied_id_order(module, rule, refs, n, expected, second):
    g = module("offline.graph_axes")
    frame = module("native_rank.frames")
    probe = module("axis_support.census")
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.10, 0.2], [-0.42, 1.0, 0.01], [-0.37, -0.7, 0.41]])[:n]
    q = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    coeff = [0.2, 0.41] + (([0.3, 0.0, 0.88] if rule == 4 else [0.0, 0.36, 0.19]) if second else [])
    recipes = [([rule] + refs + [0])[:4]] + [[2, 0, j, j] for j in range(1, n)]
    values = []
    for terminal in (False, True) if rule == 4 else (False,):
        bonds = [[0, 1]] + [[int(terminal), j] for j in range(2, n)]
        for flip in (False, True):
            codes = [r.copy() for r in recipes]
            a, b = (1, 2) if rule == 7 else (2, 3)
            if flip:
                codes[0][a], codes[0][b] = codes[0][b], codes[0][a]
            row = dict(z=[6] * n, coeff=[coeff.copy() for _ in range(n)], recipe=codes, bonds=bonds)
            row["frames"] = frame.project(row, x)
            proof = g.graph_table({"sample": row}, x, "graph")
            assert proof["projected"] == [] and len(proof["reduced"]) == 1
            assert row["frames"][0]["axis"] == expected
            assert row["recipe"] == codes and row["coeff"][0] == coeff
            batch = np.stack(
                [x, x @ q + [0.4, -0.2, 0.01], x + np.arange(3 * n).reshape(n, 3) ** 2 * 0.0003]
            )
            assert max(g.axes_native.errors(row, batch)) < 1.0e-12
            assert probe.native_error(row, x, np.random.default_rng(101)) < 1.0e-8
            values.append(row["frames"])
    assert all(v == values[0] for v in values)


@pytest.mark.parametrize("rule,index", [(4, 3), (7, 2), (6, 2)])
def test_small_nonzero_is_not_an_identity(module, rule, index):
    g = module("offline.graph_axes")
    recipe = [rule, 1, 2, 3 if rule != 7 else 0]
    coeff = [0.0] * 5
    coeff[index] = 1.0e-250
    assert g.effective(recipe, coeff, 0, 4) == recipe
    coeff[index] = 0.0
    assert g.effective(recipe, coeff, 0, 4) != recipe


def test_bad_references_and_inactive_malformed_coefficients(module):
    g = module("offline.graph_axes")
    for recipe in (
        [4, 1, 2, 2],
        [4, 2, 1, 0],
        [4, 1, 2, 9],
        [7, 2, 2, 0],
        [6, 1, 2, True],
        [77, 0, 0, 0],
        [1, 1],
    ):
        with pytest.raises(ValueError):
            g.effective(recipe, [0.1, 0.2], 0, 4)
    for coeff in ([0.1, float("nan")], [False, 0.1], [0.34, 0.2, 0.0], [".1", 0.2]):
        with pytest.raises(ValueError):
            g.effective([4, 1, 2, 3], coeff, 0, 4)
