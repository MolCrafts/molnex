"""Molecular identifiability, stable inverse and independent point-field readouts."""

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


@pytest.fixture
def water(module):
    axes = module("axes")
    t = dict(
        z=[8, 1, 1],
        q=[-0.84, 0.42, 0.42],
        net=0,
        alpha=[0.9, 0.22, 0.22],
        thole=0.39,
        bonds=[[0, 1], [0, 2]],
        recipe=[[axes.BISECT, 1, 2, 0], [axes.ZX, 0, 2, 1], [axes.ZX, 0, 1, 2]],
        coeff=[
            [0.0, 0.01, -0.02, 0.07, 0.0],
            [0.01, 0.0, 0.005, 0.0, 0.0],
            [0.01, 0.0, 0.005, 0.0, 0.0],
        ],
        smiles="[O:1]([H:2])[H:3]",
    )
    x = np.array([[0.0, 0.0, 0.0], [0.757, 0.0, 0.586], [-0.757, 0.0, 0.586]])
    return t, x


@pytest.fixture
def source(water, module):
    op = module("molecular_anchor.operator")
    row, x = water
    row = dict(row, grid=[4.0, 3.5, 3.5], core=[6.0, 1.0, 1.0])
    eq = np.array([1, 0, 0])
    h = np.random.default_rng(15).normal(size=(3, op.HIDDEN))
    stat = dict(mean=np.zeros(op.HIDDEN), scale=np.ones(op.HIDDEN) * np.sqrt(op.HIDDEN))
    return row, x, h, eq, stat


def test_molecular_moment_basis_and_forbidden_directions(module, source):
    op = module("molecular_anchor.operator")
    row, x, h, eq, stats = source
    sm = op.system(*source)
    assert sm.a.shape == (12, 8) and len(sm.spectrum) == 3
    assert np.allclose(sm.projector @ sm.projector, sm.projector)
    np.testing.assert_allclose(sm.a @ sm.projector, sm.a, atol=1e-12, rtol=0)
    u = np.arange(len(sm.components), dtype=float)
    y = sm.emit(u)
    np.testing.assert_array_equal(y[1], y[2])
    np.testing.assert_allclose(
        op.measured(dict(row, coeff=y.tolist()), x), sm.origin + sm.a @ u, atol=1e-13
    )
    assert abs(np.trace(sm.origin[3:].reshape(3, 3))) < 1e-12
    np.testing.assert_allclose(sm.origin, op.measured(row, x + [4.0, 3.0, 7.0]), atol=1e-14)
    # A constant intrinsic dipole translated off the origin changes the quadrupole.
    r = np.array([[1.0, 0.0, 0.0]])
    obs = op.aggregate([0.0], r, np.array([[0.0, 1.0, 0.0]]), np.zeros((1, 3, 3)))
    np.testing.assert_allclose(obs[3:].reshape(3, 3), [[0, 1.5, 0], [1.5, 0, 0], [0, 0, 0]])


def test_null_coordinates_change_surface_but_not_molecular_moments(module, source):
    op = module("molecular_anchor.operator")
    surface = module("surface_readout.grid")
    row, x, *_ = source
    sm = op.system(*source)
    random = np.random.default_rng(36)
    p = random.normal(size=(50, 3))
    p *= 2.5 / np.linalg.norm(p, axis=1, keepdims=True)
    shift = (np.eye(8) - sm.projector) @ random.normal(size=8)
    candidate = dict(row, coeff=sm.emit(shift).tolist())
    np.testing.assert_allclose(op.measured(candidate, x), sm.origin, rtol=0, atol=1e-14)
    delta = surface.observed(candidate, x, p) - surface.observed(row, x, p)
    assert np.linalg.norm(delta) > 1e-3
    j = surface.design(row, x, p, sm.transform)
    assert np.linalg.matrix_rank(j.reshape(-1, len(shift))) == len(shift)
    np.testing.assert_allclose(j @ shift, delta, rtol=0, atol=1e-12)


def test_reject_axis_degeneracy_and_wrong_ties(module, source):
    op = module("molecular_anchor.operator")
    row, x, h, eq, stats = source
    with pytest.raises(ValueError, match="class"):
        op.system(row, x, h, np.zeros_like(eq), stats)
    with pytest.raises(ValueError, match="Neutral"):
        op.system(dict(row, net=1), x, h, eq, stats)
    with pytest.raises(ValueError, match="singular|conditioned"):
        op.system(row, x * [1.0, 1.0, 1.0e-6], h, eq, stats)
    with pytest.raises(ValueError, match="Untied"):
        op.system(dict(row, coeff=[*row["coeff"][:2], [0.0] * 5]), x, h, eq, stats)
    with pytest.raises(ValueError, match="Unsupported"):
        op.features(dict(row, z=[8, 1, 53]), h, stats)


def test_exact_water_point_group_and_orthogonal_actions(module, source):
    s = module("symmetry_filter.symmetry")
    row, x, _, eq, _ = source
    ops = s.operations(row, x, eq)
    forbidden, info = s.allowed(ops, s.STRICT)
    assert info["fixed"] == 3 and info["operations"] == 4
    assert info["exchanges"] == 2 and info["improper"] == 2
    sm = module("molecular_anchor.operator").system(*source)
    np.testing.assert_allclose(forbidden.T @ s.COLUMN.T @ sm.a, 0.0, rtol=0, atol=1e-13)
    q = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    a = s.action(q)
    np.testing.assert_allclose(a.T @ a, np.eye(8), atol=1e-13)
    assert len(s.operations(row, x @ q + np.array([7.0, -3.0, 2.0]), eq)) == len(ops)


@pytest.mark.parametrize("singular", [0.0, 1.0e-12, 1.0e-8, 0.02, 5.0])
def test_smooth_inverse_bound_and_gradient(module, singular):
    torch = module("torch")
    m = module("symmetry_filter.smooth")
    a = torch.zeros((12, 9), dtype=torch.double)
    a[0, 0] = 1.0
    a[1, 1] = singular
    a.requires_grad_()
    inv = m.inverse(a)
    assert torch.linalg.matrix_norm(inv, ord=2) <= m.GAIN + 1e-10
    assert float(inv[1, 1].detach()) == pytest.approx(singular / (singular**2 + m.TAU**2))
    grad = torch.autograd.grad((inv @ a).sum(), a)[0]
    assert torch.isfinite(grad).all()
    assert float(grad[1, 1]) == pytest.approx(
        2 * singular * m.TAU**2 / (singular**2 + m.TAU**2) ** 2, abs=1e-10
    )


def test_graph_only_deployment_reproduces_differentiated_model(module, source):
    row, x, h, eq, stats = source
    op = module("molecular_anchor.operator")
    grid = module("surface_readout.grid")
    smooth = module("symmetry_filter.smooth")
    w = np.random.default_rng(2).normal(size=(5, op.WIDTH))
    table, n = grid.deploy((row, h, eq), stats, w)
    assert table["q"] == row["q"] and n < w.size
    sm = op.system(*source)
    np.testing.assert_allclose(table["coeff"], sm.emit(sm.raw(w, False)), atol=1e-13)
    filtered, n1 = smooth.predict((row, x, h, eq), stats, w)
    assert filtered["coeff"][1] == filtered["coeff"][2]
    assert 0 < n1 < w.size
    assert np.linalg.norm(np.asarray(filtered["coeff"]) - table["coeff"]) > 1e-4


def test_point_probe_charge_limit_and_negative_gradient(module, source):
    row, x, *_ = source
    grid = module("surface_readout.grid")
    fit = module("surface_readout.calibrate")
    p = np.array([[1.45, 0.9, 0.3], [0.55, 0.03, 3.12], [-2.1, 0.3, 0.6]])
    expected = fit.probe(row, x, p)
    field = grid.observed(row, x, p)
    np.testing.assert_allclose(field, expected, atol=1.0e-10, rtol=0)
    for j, v in enumerate(np.eye(3)):
        step = 2.0e-5
        grad = (
            grid.observed(row, x, p - step * v)[:, 0] - grid.observed(row, x, p + step * v)[:, 0]
        ) / (2 * step)
        np.testing.assert_allclose(grad, field[:, 1 + j], atol=2e-7)
    with pytest.raises(ValueError, match="collides"):
        grid.observed(row, x, x)


@pytest.mark.parametrize("mode", ["F", "JF"])
def test_summary_equivalence_and_no_middle_shell_inputs(module, source, mode):
    op = module("molecular_anchor.operator")
    grid = module("surface_readout.grid")
    linear = module("surface_readout.linear")
    ref = module("reference")
    row, x, *_ = source
    sm = op.system(*source)
    rng = np.random.default_rng(9)
    observed = []
    for s in grid.SHELLS:
        p = ref.points(row["z"], x, scales=(s,), count=34)
        observed.append(np.column_stack((p, rng.normal(size=(len(p), 4)))))
    entry = dict(dipole=[0.0, 0.0, 0.4], quadrupole=np.zeros((3, 3)))
    systems = linear.components(source[:4], observed, sm, entry)
    gram = linear.compress(systems)
    observed[1][:, 3:] += 1.0e15
    after = linear.components(source[:4], observed, sm, entry)
    np.testing.assert_array_equal(gram, linear.compress(after))
    scale = np.sqrt(gram[:, -1, -1])
    q = linear.joint(systems, scale, mode)
    g = linear.local(gram, scale, mode)
    np.testing.assert_allclose(g, q.T @ q, atol=1e-12)
    assert g[-1, -1] == pytest.approx(1.0)
    unknown = rng.normal(size=(len(sm.components), 7))
    packed = linear.factor(g, unknown)
    truth = np.column_stack((q[:, :-1] @ unknown, q[:, -1]))
    np.testing.assert_allclose(packed.T @ packed, truth.T @ truth, atol=1e-11)
