"""The scalar response envelope and the shape diagnostic must respect their scope."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for folder in (root, root / "response"):
        monkeypatch.syspath_prepend(str(folder))
    return (
        importlib.import_module("response_limits.capacity"),
        importlib.import_module("response_limits.refine"),
    )


def test_equal_site_envelope_covers_mutual_solutions(modules):
    model, _ = modules
    op = model.Operator([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [0.2, 1.7, 0.0], [2.0, 2.0, 0.0]])
    proof = model.tied_bound(op, threshold=45.0)
    first = 1.0 / model.c.HIGH
    for lo, hi, drift, minimum, bound in proof["parts"]:
        assert lo == first and drift < minimum and bound <= proof["upper"] < 45.0
        first = hi
        h = op.matrix(np.full(op.n, 2.0 / (lo + hi)))[0]
        for x in np.linspace(lo, hi, num=7):
            a = np.full(op.n, 1.0 / x)
            assert np.linalg.norm(op.matrix(a)[0] - h, ord=2) <= drift
            assert model.isotropic(op.solve(a, False)) <= bound
    assert first == 1.0 / model.c.LOW


def test_charge_projection_is_rotation_covariant_and_nonnegative(modules):
    model, _ = modules
    rng = np.random.default_rng(316)
    x = rng.normal(size=(8, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    xc = x - x.mean(0)
    delta = 0.73 * (xc.T @ xc)
    s, u = model.charge_flow(x, delta)
    t, v = model.charge_flow(x @ q + 11, q.T @ delta @ q)
    assert t == pytest.approx(s) and s == pytest.approx(0.73)
    np.testing.assert_allclose(v, q.T @ u @ q, atol=1e-12)
    assert model.charge_flow(x, -delta)[0] == 0
    with pytest.raises(ValueError, match="No carbon"):
        model.charge_flow(x * 0, delta)


def test_stationarity_respects_active_upper_bound(modules):
    model, refine = modules
    x = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    op = model.Operator(x)
    a = np.array([1.0, 1.0])
    objective = model.Objective(op, np.array([0, 0]), a, np.eye(3) * 500, 3, 0.0)
    solution, log = refine.stationary(objective, np.array([0.0]))
    assert log["kkt"] < 1e-8
    assert log["error"] > 0.8
    np.testing.assert_allclose(solution, model.c.HIGH, atol=1e-9, rtol=0.0)
