"""Small exact fixtures for the two static-table evaluations. No panel files."""

from __future__ import annotations

import importlib
import itertools
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def mod(monkeypatch):

    pytest.importorskip("h5py")
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for k in (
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
    ):
        monkeypatch.syspath_prepend(str(root / k))
    return importlib.import_module


def test_projection_charged_translation(mod):
    m = mod("conformers.bound")
    x = np.random.default_rng(99).normal(size=(31, 4, 3))
    q = np.array([0.1, 0.1, 0.7, 0.1])
    eq = [4, 4, 9, 4]
    obs = m.dipole(x, q)
    np.testing.assert_allclose(obs, m.dipole(x + np.array([30.0, 44.0, 19.0]), q), atol=1e-12)
    res = m.projection(x, obs, 1, eq)
    assert res["rank"] == 1 and res["rms"] < 1e-12 and res["conservation"] < 1e-12
    assert m.projection(x, obs, 1, [3, 3, 3, 3])["rms"] > 0.5
    assert m.basis(eq).shape == (4, 1)


def test_axis_projection_and_masks(mod):
    m = mod("conformers.capacity")
    a = mod("axes")
    rng = np.random.default_rng(137)
    xyz = rng.normal(size=(60, 4, 3))
    eq = [1, 2, 3, 3]
    recipe = np.array(
        [[a.ZX, 1, 2, 3], [a.LINE, 0, 2, 1], [a.PAIR, 1, 0, 3], [a.PAIR, 1, 0, 2]], np.int64
    )
    axial, signed = m.local(xyz, recipe)
    assert not np.any(axial[:, 1]) and not np.any(signed[:, 1:])
    mu = 0.4 * signed[:, 0] + 0.7 * axial[:, 0]
    result = m.study(xyz, mu, 0, eq, recipe, check=True)
    assert result["both"]["rms"] < 1.0e-10 and result["axial"]["rms"] > 0.1
    assert result["tied"]["rms"] >= result["free"]["rms"]
    assert result["tied"]["rms"] >= result["per_frame"]["rms"]


def test_scaffold_weighting(mod):
    m = mod("conformers.resample")
    arr = np.array([[4.0, 1.0], [3.0, 1.0], [5.0, 1.0], [1.0, 0.5], [0.1, 1.2]])
    group = np.array(["z", "z", "z", "x", "y"])
    rng = np.random.default_rng(137)
    ids = rng.integers(3, size=(401, 3))
    blocks = [arr[group == k] for k in sorted(set(group))]
    draws = [np.vstack([blocks[i] for i in row]).mean(0) for row in ids]
    want = np.quantile(draws, [0.025, 0.975], axis=0)
    np.testing.assert_allclose(m.bootstrap(arr, group, replicates=401), want)
    np.testing.assert_allclose(m.bootstrap(arr[::-1], group[::-1], replicates=401), want)
    with pytest.raises(ValueError):
        m.bootstrap(arr, group[1:])


def test_linear_bound_weighted_groups_and_disks(mod):
    b = mod("conformers.bounded")
    count = np.array([2, 1, 3])
    grid = np.array(list(itertools.product(np.arange(-1.5, 1.51, 1 / 6), repeat=3)))
    grad = np.array([2.0, -3.0, 4.0, 0.0, -2.0, 3.0, 4.0, 0.6, 0.8])
    for net in (-2, 0, 1):
        allowed = grid[np.isclose(grid @ count, net)]
        exact = (allowed @ grad[:3]).min()
        assert b.linear_minimum(grad[:3], count, net, 0.0) == pytest.approx(exact)
        assert b.linear_minimum(grad, count, net, 0.5) == pytest.approx(exact - 4.0)


def test_optimality_interval(mod):
    pytest.importorskip("clarabel")
    b = mod("conformers.bounded")
    a = np.array([np.eye(3)])
    val = np.array([[3.0, 4.0, 3.0]])
    v, r = b.solve(a, val, np.array([2]), 1, 0.5, 0.0)
    np.testing.assert_allclose(v, [0.5, 0.4, 0.3], atol=1e-7)
    exact = np.sqrt(2.5**2 + 4.5**2)
    assert r["lower"] <= exact + 1e-10 and r["rms"] == pytest.approx(exact)
    assert r["gap"] < 1e-6


def test_missing_methods_and_gates(mod):
    s = mod("multiframe.stats")
    rows = []
    for i in range(3):
        scores = {k: [j + 1.0] * 5 for j, k in enumerate(s.OWN)}
        if i:
            scores["ff"] = [2.0] * 5
        if i == 2:
            scores.update(pol=[3.0] * 5, pol_q=[4.0] * 5)
        rows.append(
            dict(
                group=str(i),
                uid=str(i),
                net=i - 1,
                scores=scores,
                positive_homo=i == 1,
                elements=[1, 6],
            )
        )
    group = s.panel(rows)
    assert [group[k]["n"] for k in ("own", "ff", "common")] == [3, 2, 1]
    groups = dict(independent=group, second=group)
    assert s.criteria(groups)["passes_both_baselines"] and not s.criteria(groups)["reject_general"]
    group["own"]["paired"]["m24-b8m"]["lower"] = [-0.2, 0.1]
    assert s.criteria(groups)["worse_vs_b8m"]["second"] == ["dipole_D"]
    rows[-1]["scores"].pop("pol_q")
    with pytest.raises(ValueError, match="coverage"):
        s.panel(rows)


def test_scoring_masks_and_tails(mod):
    s = mod("conformers.stats")
    err = s.evaluate.errors(np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]]), np.zeros((2, 3)))
    np.testing.assert_allclose(err, [1.5, 3.0 / np.sqrt(2), 2.85, 3.0])
    rows = [
        dict(
            group="a", uid=str(i), frames=2, scores={k: [n + 1.0] * 4 for n, k in enumerate(s.BASE)}
        )
        for i in range(2)
    ]
    stats = s.panel(rows)
    assert stats["n"] == 2 and stats["scaffolds"] == 1
    assert stats["paired"]["m24-b8m"]["upper"] == [-1.0, -1.0]
    assert stats["paired"]["r1_mu-r1"]["lower"] == [4.0, 4.0]
