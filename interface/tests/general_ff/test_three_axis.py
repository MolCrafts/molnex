"""Exact-plane behavior, continuity, derivatives and independent tensor transformations."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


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


def test_ligand_lengths_handedness_and_planar_limit(module):
    f = module("three_axis.forecast")
    xyz = f.ligands([2, 3, 4], [0.0, -0.6, 0.8], [0, np.pi / 2, np.pi])
    np.testing.assert_allclose(
        xyz, [[0, 0, 0], [2, 0, 0], [0, 2.4, -1.8], [-2.4, 0, 3.2]], rtol=0, atol=1e-15
    )
    lengths = np.linalg.norm(xyz[1:] - xyz[0], axis=1)
    np.testing.assert_allclose(lengths, [2, 3, 4], rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        f.shape(2, 0, (0, 90, 270)),
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, -2, 0]],
        rtol=0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "lengths,heights,azimuths",
    [
        ([1, 2], [0] * 3, [0] * 3),
        ([1, 0, 1], [0] * 3, [0] * 3),
        ([1] * 3, [0, 1.01, 0], [0] * 3),
        ([1] * 3, [0] * 3, [np.nan, 2, 4]),
    ],
)
def test_ligands_reject_incomplete_or_nonphysical_input(module, lengths, heights, azimuths):
    with pytest.raises(ValueError, match="three-ligand"):
        module("three_axis.forecast").ligands(lengths, heights, azimuths)


def sample():
    return dict(
        z=[7, 1, 1, 1],
        q=[-0.9, 0.3, 0.3, 0.3],
        bonds=[[0, 1], [0, 2], [0, 3]],
        recipe=[[5, 1, 2, 3], [2, 0, 1, 1], [2, 0, 2, 2], [2, 0, 3, 3]],
        coeff=[[0.0, 0.025, 0.08, 0.01, 0.0]] + [[0.0, 0.01, 0.02, 0.0, 0.0]] * 3,
    )


def test_forecast_replay_is_bound_to_the_exact_seal_and_every_grid(module, tmp_path):
    import hashlib
    import json

    record = module("recorded_sources")
    seal = tmp_path / "lock.json"
    before = {"a": "first", "b": "second"}
    native = {"a": "one", "b": "two"}
    seal.write_text(json.dumps({"predictions": before}))

    def fingerprint(values):
        blob = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    table = {record.digest(seal): (fingerprint(before), fingerprint(native))}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(record, "_FORECASTS", table)
        assert record.forecasts_match(seal, before, dict(reversed(native.items())))
        assert not record.forecasts_match(seal, before, {"a": "one"})
        assert not record.forecasts_match(seal, before, {**native, "b": "changed"})
        assert not record.forecasts_match(seal, {**before, "b": "changed"}, native)
        seal.write_text(seal.read_text() + "\n")
        assert not record.forecasts_match(seal, before, native)
        assert record.forecasts_match(seal, native, native)


def test_factor_is_c2_at_saturation(module):
    m = module("three_axis.moments")
    x = torch.tensor(
        [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=torch.float64, requires_grad=True
    )
    y = m.factor(x)
    (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (u,) = torch.autograd.grad(g.sum(), x)
    torch.testing.assert_close(y.flip(0), -y)
    torch.testing.assert_close(g.flip(0), g)
    torch.testing.assert_close(u.flip(0), -u)
    assert g[3].item() == 15.0 / 8.0
    for j in [0, 1, -2, -1]:
        assert abs(y[j].item()) == 1.0 and g[j].item() == u[j].item() == 0.0


@pytest.mark.parametrize("level", [0.0, 1.0e-8, -1.0e-8, 0.1, 0.4, -0.4])
def test_exact_moment_with_orientation_and_permutation(module, level):
    f = module("three_axis.forecast")
    m = module("three_axis.moments")
    row = sample()
    x = torch.from_numpy(f.shape(1.01, level))
    mu, t = m.lab(row, x)
    torch.testing.assert_close(mu[0, 2], m.factor(x.new_tensor(3 * level)) * 0.025)
    torch.testing.assert_close(t[0], torch.diag(x.new_tensor([-0.08 / 3, -0.08 / 3, 2 * 0.08 / 3])))
    if abs(level) > 0.35:
        old = m.rigid.lab(row, x)
        torch.testing.assert_close((mu, t), old)
    p = [0, 2, 1, 3]
    rot = torch.from_numpy(np.linalg.qr(np.random.default_rng(101).normal(size=(3, 3)))[0])
    for q in [rot, -rot]:
        a, b = m.lab(row, x[p] @ q + 1.23)
        torch.testing.assert_close(a, mu[p] @ q)
        torch.testing.assert_close(b, q.T @ t[p] @ q)


@pytest.mark.parametrize("height", [0.0, 0.14, 0.4])
def test_geometric_jacobian_at_plane_and_skew(module, height):
    f = module("three_axis.forecast")
    m = module("three_axis.moments")
    x = torch.from_numpy(f.shape(1.42, height, (0, 114, 242))).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda v: m.lab(sample(), v), (x,), eps=1.0e-6, atol=1.0e-8, rtol=1.0e-5, fast_mode=True
    )


def test_three_remains_active_at_exact_plane(module):
    f = module("three_axis.forecast")
    m = module("three_axis.moments")
    row = sample()
    x = torch.from_numpy(f.shape(1.0, 0.0)).requires_grad_(True)
    mu, t = m.lab(row, x)
    assert abs(mu[0, 2]) < 1.0e-14 and t[0, 2, 2] > 0.05
    (g,) = torch.autograd.grad(mu[0, 2], x)
    torch.testing.assert_close(g[:, 2], x.new_tensor([-3.0, 1.0, 1.0, 1.0]) * 0.025 * 15.0 / 8.0)
    bad = x.detach().clone()
    bad[2] = bad[1] * 1.2
    with pytest.raises(ValueError, match="Degenerate"):
        m.lab(row, bad)


def test_three_tag_does_not_reinterpret_old_arrays(module):
    f = module("three_axis.forecast")
    m = module("three_axis.export")
    row = sample()
    with pytest.raises(ValueError, match="references"):
        m.normal(dict(row, z=[7, 1, 8, 1]))
    raw = m.normal(row)
    assert row["recipe"][0][0] == 5 and raw["recipe"][0][0] == 6
    xyz = f.shape(1.0, 0.0)
    assert m.references(row) == [0]
    with pytest.raises(ValueError):
        m.patch("multipole 1 0\n", [row], [xyz])


def test_c2_screen_accepts_plane_and_rejects_true_bad_geometry(module):
    m = module("three_axis.export")
    a = module("three_axis.fixtures")
    t = module("permanent_export.topology").decode(a.request(2, ["NH3", "H2O"]))
    names = ("NH3", "H2O")
    g = a.geometry(t, names, a.pair(names, 0.0))
    with pytest.raises(ValueError, match="Singular"):
        m.coordinates.bind(t, g)
    out = m.bind(t, g)
    assert len(out[0]) == 2
    g["instances"][0]["atoms"][1][2] = 3.0
    with pytest.raises(ValueError, match="connectivity"):
        m.bind(t, g)


def test_preserves_planar_boron_normal_axis(module):
    f = module("three_axis.fixtures")
    t = module("permanent_export.topology").decode(f.request(2, ["BH3", "H2O"]))
    assert t.templates[t.refs["BH3"]].recipe[0][0] == 6
    g = f.geometry(t, ("BH3", "H2O"), f.pair(("BH3", "H2O"), 0.0))
    a, b = module("three_axis.export").bind(t, g)
    assert len(a) == len(b) == 2


def test_linear_readout_elimination_matches_minimax_error(module):
    from scipy.optimize import linprog

    calc = module("three_axis.attain").lower_bounds
    h = np.array([0.001, 0.025, 0.10, 0.20, 0.40])
    x = np.minimum(3 * h, 1.0)
    f = (15 * x - 10 * x**3 + 3 * x**5) / 8
    k = -1.7
    exact = calc(h, f, k * h - 0.3 * f, k)
    assert max(exact[m]["worst_at_least_D"] for m in ("fixed", "joint")) < 1e-14
    y = 1.1 * h + 0.4 * f + 0.2 * f**3
    result = calc(h, f, y, k)
    for mode, design, rhs in (
        ("fixed", f[:, None], y - k * h),
        ("joint", np.column_stack([h, f]), y),
    ):
        a = np.vstack((design, -design))
        target = np.concatenate((rhs, -rhs))
        sol = linprog(
            [0.0] * a.shape[1] + [1.0],
            A_ub=np.column_stack([a, -np.ones(len(a))]),
            b_ub=target,
            bounds=(None, None),
        )
        assert sol.success
        assert 0 < sol.fun == pytest.approx(result[mode]["worst_at_least_D"], abs=2e-11)
    assert result["fixed"]["worst_at_least_D"] > result["joint"]["worst_at_least_D"]


def test_degenerate_height_panel_rejected(module):
    calc = module("three_axis.attain").lower_bounds
    with pytest.raises((RuntimeError, ValueError), match="No independent heights"):
        calc([1, 2, 3], [2, 4, 6], [0, 1, 2], 0)


def test_coverage_variance_matches_full_recipe_on_random_graphs(module):
    census = module("three_axis.coverage_check")
    rng = np.random.default_rng(12261)
    for _ in range(50):
        n = int(rng.integers(5, 40))
        z = rng.choice([6, 7, 8], size=n)
        ids = rng.integers(0, 3, size=n)
        pairs = np.array([(rng.integers(0, i), i) for i in range(1, n)])
        nodes = np.zeros((n, 24))
        nodes[:, 22] = rng.integers(0, 2, size=n)
        rule = census.axes.recipes(z, pairs, ids, nodes)
        target = np.flatnonzero(np.isin(rule[:, 0], [census.axes.THREE, census.axes.NORMAL]))
        np.testing.assert_array_equal(census.pick(z, ids, pairs), target)


def test_census_distinguishes_sp2_from_three_and_exact_plane(module):
    census = module("three_axis.coverage_check")
    f = module("three_axis.forecast")
    node = np.zeros((4, 24))
    z = np.array([7, 1, 1, 1])
    p = np.array([[0, 1], [2, 0], [0, 3]])
    eq = np.array([0, 1, 1, 1])
    x = f.shape(1.01, 0.0)
    [a] = census.classify(z, eq, p, node, x, 0)
    assert a["mode"] == "THREE" and not a["live"] and a["height"] == 0
    node[0, 22] = 1
    [a] = census.classify(z, eq, p, node, x, 0)
    assert a["mode"] == "NORMAL" and a["live"] and a["height"] == 0
    eq[1] = 2
    assert not census.classify(z, eq, p, node, x, 0)
    eq[1] = 1
    z[1] = 6
    assert not census.classify(z, eq, p, node, x, 0)
