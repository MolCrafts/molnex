"""Sanity checks for pair-weighted uncertainty and curve statistics, using no panel scores."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):

    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for k in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "medium",
    ):
        monkeypatch.syspath_prepend(str(root / k))
    return importlib.import_module


def test_equal_weight_and_vectors(modules):
    m = modules("generalization.paired")
    ids = np.array([0, 0, 0, 1, 2, 2])
    rows = [dict(pair=str(i), first=str(i), second=str(i + 1)) for i in range(3)]
    err = np.array([3.0, 3.0, 3.0, 6.0, 0.0, 0.0])
    values = {k: np.column_stack([x, np.zeros((6, 2))]) for k, x in (("a", err), ("b", err + 1))}
    r = m.aggregate(values, ids, np.ones(6, bool), rows, [("a", "b")], "pairs")
    a = r["metrics"]["a"]
    assert a["pair_mae"] == 3.0 and a["mean_pair_rmse"] == 3.0 and a["pooled_mae"] == 2.5
    assert a["axis_bias"] == [2.5, 0.0, 0.0] and "pair_bias" not in a
    test = r["paired"]["a-b"]
    assert test["pairs"]["upper"] == [-1.0, -1.0] and test["pairs"]["both"]
    rows[1]["pair"] = rows[0]["pair"]
    with pytest.raises(ValueError, match="same dimer"):
        m.aggregate(values, ids, np.ones(6, bool), rows)


def test_monomer_draws_include_squared_self_pairs(modules):
    m = modules("generalization.paired")
    pairs = [(str(i), str(j)) for i in range(5) for j in range(i + 1)]
    v = np.array([[1.0, 2.0] if x == y else [0.0, 0.0] for x, y in pairs])
    interval = m.endpoint(v, pairs)
    rng = np.random.default_rng(137)
    counts = rng.multinomial(5, [0.2] * 5, size=4096)
    diag = np.sum(counts**2, axis=1)
    exact = 2 * diag / (25 + diag)
    np.testing.assert_allclose(
        interval, np.quantile(exact, [0.025, 0.975])[:, None] * np.array([1.0, 2.0])
    )
    np.testing.assert_array_equal(m.endpoint(v, pairs), interval)


def test_range_slopes_do_not_bridge_curves(modules):
    pytest.importorskip("lmdb")
    stats = modules("long_range.report")
    x = np.array([0.0, 1.0, 3.0, 0.0, 0.1, 0.2])
    y = x * x
    f = np.column_stack([-2 * x, np.zeros((6, 2))])
    a = dict(
        pid=np.repeat([0, 1], 3),
        energy=y,
        gap=x,
        force=f,
        order=np.tile([97, 98, 99], 2),
        test=y + 3 + x,
        f_test=f + np.array([-1.0, 0.0, 0.0]),
    )
    errors, same = stats.residuals(a, ["test"])
    np.testing.assert_array_equal(same, [True, True, False, True, True])
    np.testing.assert_allclose(errors["slope"]["test"][same], -1.0)
    np.testing.assert_allclose(errors["energy"]["test"], [-3.0, -2.0, 0.0, -0.2, -0.1, 0.0])
    np.testing.assert_allclose(errors["axis"]["test"], -1.0)
    np.testing.assert_allclose(errors["shift"]["test"], 0.0, atol=1e-15)
    a["gap"][2] = 1.0
    with pytest.raises(ValueError, match="far field"):
        stats.residuals(a, ["test"])


def test_denies_unsealed_evaluation(modules, tmp_path):
    panels = modules("generalization.panels")
    with pytest.raises(ValueError, match="Missing"):
        panels.locks("organic", {"27A": (tmp_path, None)})
    with pytest.raises(ValueError, match="Unsigned"):
        panels.locks("shef", {"27A": (tmp_path, None)})
    with pytest.raises(ValueError):
        panels.locks("unknown", {})
