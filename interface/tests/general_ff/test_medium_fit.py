"""Regression tests for the size-transfer ablation while retaining native radial parameters."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    torch = pytest.importorskip("torch")
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(src))
    return SimpleNamespace(
        k=importlib.import_module("medium_fit.kernel"),
        t=importlib.import_module("medium_fit.training"),
        parent=importlib.import_module("rigid_force.kernel"),
        torch=torch,
    )


def test_per_domain_mass(modules):
    k = modules.k
    t = modules.torch
    a = dict(
        has_force=np.array([False, False, True, True, True]), medium=np.array([False] * 4 + [True])
    )
    f = modules.t.batch_weight(a, np.arange(5), 1, (2, 1))
    meta = t.zeros((6, 9), dtype=t.double)
    meta[:5, 8] = t.as_tensor(f)
    meta[:5, 4] = t.as_tensor([0, 0, 1, 1, 2])
    meta[:5, 5] = t.as_tensor([0.25, 0.75, 0.5, 0.5, 1.0])
    mix = t.as_tensor(np.repeat(k.TAU, 2))
    emass, fmass = k.masses(meta, mix)
    for m in (emass, fmass):
        t.testing.assert_close(m.sum(0), t.ones_like(mix))
        assert not m[-1].any()
    t.testing.assert_close(emass[:2].sum(0), t.full_like(mix, 0.5))
    t.testing.assert_close(fmass[4], mix)
    t.testing.assert_close(2 * emass[4], mix)
    assert emass[4, :2].sum() == fmass[4, :2].sum() == 0


def inputs(modules):
    t = modules.torch
    rng = np.random.default_rng(137)

    def dbl(v):
        return t.as_tensor(np.asarray(v, float))

    fixed = (
        dbl(rng.normal(0, 0.06, (5, 1024))),
        dbl(np.tile([12.0, 2.5, 10.0, 1.4], (5, 1))),
        dbl([1.3, 0.32, 0.95, 0.3]),
        dbl(rng.normal(0, 0.003, (1024, 8, 4))),
        dbl(np.ones((1024, 8, 1))),
        dbl([0, 1] * 4),
        dbl([0.5] * 8),
        dbl(np.repeat(modules.k.TAU, 2)),
    )
    packed = (
        t.as_tensor([[0, 2, 1, 0, 4], [1, 3, 2, 2, 4], [0, 0, 1, 2, 3]]),
        dbl([2.1, 2.4, 2.6, 1.8, 8.0]),
        dbl(
            [
                [0.2, -0.1, -0.5, 1, 0, 1, 1, 0, 0],
                [0.1, 0.1, 0, 0, 1, 1, 1, 1, 1],
                [0.2, 0.4, 0, 0, 2, 1, 1, 1, 1],
                [0] * 9,
            ]
        ),
        t.as_tensor([[2, 3, 4], [1, 2, 3]]),
        dbl([[1, 0, 0], [0, 1, 0], [0, 0, 0]]),
        dbl(np.zeros((4, 2, 3))),
    )
    return fixed, packed


def test_control_is_independent_of_new_targets(modules):
    k = modules.k
    t = modules.torch
    f, p = inputs(modules)
    w = t.zeros(k.SHAPE, dtype=t.double)
    v = t.func.grad(k.objective, has_aux=True)
    g, s = v(w, f, p)
    assert t.isfinite(g).all() and (g.norm(dim=0) > 0).all()
    pred = k.predict(w, f, p)
    assert not pred[-1].any()
    t.testing.assert_close(pred, modules.parent.forward(w, f, p))
    p[2][2, 0] += 3
    p[-1][2, 0, :] += 7
    h, r = v(w, f, p)
    t.testing.assert_close(h[:, :2], g[:, :2], atol=0, rtol=0)
    t.testing.assert_close(s[:, :2], r[:, :2], atol=0, rtol=0)
    assert (g[:, 2:] - h[:, 2:]).abs().sum() > 0


def test_fullgraph_transfer_objective(modules):
    k = modules.k
    t = modules.torch
    f, p = inputs(modules)
    w = t.zeros(k.SHAPE, dtype=t.double)
    fn = t.func.grad(k.objective, has_aux=True)
    status = t._dynamo.explain(fn)(w, f, p)
    assert status.graph_count == 1 and status.graph_break_count == 0
    expected = fn(w, f, p)
    observed = t.compile(fn, fullgraph=True, backend="eager", dynamic=False)(w, f, p)
    for x, y in zip(expected, observed, strict=True):
        t.testing.assert_close(x, y)


def test_each_mode_has_its_own_reference(modules):
    score = modules.t.report
    origin = np.arange(1.0, 11.0).reshape(5, 2)
    assert score(origin, origin)["score"] == pytest.approx(1.0)
    v = origin.copy()
    v[-1] *= 0.5
    assert score(v, origin)["score"] == pytest.approx(0.85)
    with pytest.raises(ValueError):
        score(origin, origin * 0)
    with pytest.raises(ValueError):
        score(v * np.nan, origin)


@pytest.mark.parametrize("forces", [False, True])
def test_compact_miniature_retains_gradients(modules, forces):
    t = modules.torch
    k = modules.k
    fixed, p = inputs(modules)
    if not forces:
        p[2][:, 7:] = 0.0
        p[3][1] = 3
    # The gap in live site indices tests the inverse map as well as padding.
    f = (t.cat((fixed[0][:1], fixed[0])), t.cat((fixed[1][:1], fixed[1])), *fixed[2:])
    addr = p[0][:2]
    addr[addr > 0] += 1
    short, b = modules.t.compact(f, p, 5)
    assert b[0].shape == (3, 4) and b[3].shape == (2, 2 if forces else 0)
    assert len(short[0]) == len(short[1]) == 4
    w = t.zeros(k.SHAPE, dtype=t.double)
    fn = t.func.grad(k.objective, has_aux=True)
    for full, pruned in zip(fn(w, f, p), fn(w, short, b), strict=True):
        t.testing.assert_close(full, pruned, atol=1e-11, rtol=1e-11)
    with pytest.raises(ValueError, match="Invalid live site"):
        modules.t.compact(f, p, 4)
    p[2][1, 6] = 0.0
    with pytest.raises(ValueError, match="Non-prefix"):
        modules.t.compact(f, p, 5)


def test_tiny_examples_balance_legacy_and_new_signals(modules):
    x = modules.t.Samples.__new__(modules.t.Samples)
    x.arr = dict(
        pair=np.repeat(np.arange(17), 2),
        has_force=np.arange(34) >= 18,
        sapt=np.arange(34) < 18,
        medium=np.arange(34) >= 26,
        y=np.ones(34),
        dispersion=-np.ones(34),
        rep0=np.full(34, 2.0),
    )
    x.rng_order = np.arange(34)
    np.testing.assert_array_equal(x.tiny_ids("des"), np.arange(0, 16, 2))
    np.testing.assert_array_equal(x.tiny_ids("gradient"), np.arange(18, 26, 2))
    np.testing.assert_array_equal(x.tiny_ids("medium"), np.arange(18, 34, 2))
    x.arr["has_force"][24:26] = False
    with pytest.raises(ValueError, match="Insufficient"):
        x.tiny_ids("medium")


def test_readout_overfit_budget_is_bounded(modules):
    check = importlib.import_module("fixed_fit.contract").tiny_steps
    assert check(modules.k) == 2048
    assert check(importlib.import_module("coupled_fit.kernel")) == 2048
    assert check(importlib.import_module("rank_coulomb.kernel")) == 512
    for x in (0, True, 511, 2049, 512.0):
        with pytest.raises(ValueError, match="Invalid tiny-set"):
            check(SimpleNamespace(TINY_STEPS=x, TOTAL=8192))
