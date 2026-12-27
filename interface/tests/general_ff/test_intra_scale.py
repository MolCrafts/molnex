"""Test the frozen 1–4 design without an engine, external packages or quantum labels."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(root))
    return (
        importlib.import_module("intra_scale.fit"),
        importlib.import_module("intra_scale.score"),
    )


def test_one_scale_slope_and_degenerate_case(modules):
    fit, m = modules
    x = np.linspace(-2.0, 3.0, 48).reshape(24, 2)
    for target, s in [(-1.0, 0.0), (0.65, 0.65), (2.0, 1.0)]:
        result = fit.solve([(-x * target, x), (-2 * x * target, 2 * x)])
        assert result["s"] == pytest.approx(s)
        assert result["unconstrained"] == pytest.approx(target)
        assert result["points"] == 48
    assert fit.solve([(x, 0 * x)])["s"] == m.plan.BASE


def test_probes_are_excluded_and_torque_is_signed(modules):
    _, m = modules
    key = "ethanol-CO"
    a = m.plan.angle_array(key)
    e = 98.0 - np.sin(a[:, 0])
    # A common shift of the two derivative points cannot change either the mean or the barrier.
    e[-2:] += 42.0
    x = m.centered(key, dict(energy=e, torque=np.cos(a)))
    assert x["projection"] < 1.0e-6
    assert np.allclose(x["energy"], -np.sin(a[:24, 0]))
    with pytest.raises(ValueError, match="sign"):
        m.centered(key, dict(energy=e, torque=-np.cos(a)))
    with pytest.raises(ValueError, match="Partial"):
        m.centered(key, dict(energy=e, torque=np.cos(a[:-1])))


def test_coupled_surface_uses_global_mean_and_both_axes(modules):
    _, m = modules
    angles = m.plan.angle_array(m.MAP)
    e = 3 + np.cos(angles[:, 0])
    t = np.ones_like(angles)
    t[:, 1] = 3
    x = m.centered(m.MAP, dict(energy=e, torque=t))
    y = m.centered(m.MAP, dict(energy=e * 0, torque=t * 0))
    s = m.compare(x, y)
    assert len(x["energy"]) == 96 and x["projection"] is None
    assert np.std(x["energy"]) == pytest.approx(2**-0.5)
    assert s["by_axis"] == [1.0, 3.0] and s["torque_mae"] == 2.0
    assert s["barrier"] == pytest.approx(float(np.ptp(e)))


def test_primary_macro_follows_molecule_then_axis(modules):
    _, m = modules
    ref = {}
    pred = {}
    for k in m.plan.TEST:
        a = m.plan.angle_array(k)
        r = np.sin(a).sum(axis=1)
        ref[k] = dict(energy=r * 0, torque=a * 0)
        pred[k] = {}
        for model in m.seal.ALL:
            gain = 1.0 if model != "fit" else 0.2
            # One larger propane axis, two axes each for the two alcohols.
            if k == "propane-CC":
                gain *= 4
            if k.split("-")[0] not in m.plan.NEW:
                gain *= 100
            pred[k][model] = dict(energy=gain * r + 8.1, torque=-gain * np.cos(a))
    ev = m.evaluate(pred, ref)
    expected = 2 * np.mean(abs(np.sin(m.plan.ALPHA)))
    assert ev["groups"]["new"]["base"]["energy_mae"] == pytest.approx(expected)
    assert ev["groups"]["new"]["fit"]["torque_mae"] == pytest.approx(0.2 * expected)
    assert ev["groups"]["all_axes"]["base"]["energy_mae"] > 10 * expected
    assert ev["decision"]["passed"] is True
    pred.pop(m.MAP)
    with pytest.raises(ValueError, match="Incomplete"):
        m.evaluate(pred, ref)


def test_regression_on_any_new_graph_blocks_an_average_gain(modules):
    _, m = modules

    def pair(e, t):
        return dict(base=dict(energy_mae=1.0, torque_mae=1.0), fit=dict(energy_mae=e, torque_mae=t))

    graph = {k: pair(0.6, 0.7) for k in m.plan.NEW}
    graph["propane"] = pair(1.1, 0.2)
    assert m.decide(pair(0.9, 0.8), graph)["passed"]
    assert not m.decide(pair(1.0, 0.8), graph)["passed"]
    graph["propane"] = pair(0.3, 1.101)
    d = m.decide(pair(0.9, 0.8), graph)
    assert not d["passed"] and d["over_limit"]["propane"] == ["torque_mae"]
    del graph["propane"]
    with pytest.raises(ValueError, match="Missing"):
        m.decide(pair(0.1, 0.4), graph)


def test_assignments_cover_all_points_once(modules):
    _, m = modules
    tasks = m.seal.tasklist()
    assert len(tasks) == len(set(tasks)) == 356
    assert all(sum(k == name for k, _ in tasks) == 26 for name in m.plan.AXES)
    assert sum(k == m.MAP for k, _ in tasks) == 96
    assert set(tasks) == {(k, i) for k in m.plan.TEST for i in range(len(m.plan.angle_array(k)))}
