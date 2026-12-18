"""Planar ligand identity, odd graph readout and physical/effective separation."""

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


PROPENE = "[C:1]([H:2])([H:3])=[C:4]([H:5])[C:6]([H:7])([H:8])[H:9]"
AMIDE = "[N:1]([H:2])([H:3])[C:4]([H:5])=[O:6]"
ETHENE = "[C:1]([H:2])([H:3])=[C:4]([H:5])[H:6]"


def propene():
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.5, 0.9, 0],
            [-0.5, -0.9, 0],
            [1.34, 0, 0],
            [2.0, -0.9, 0],
            [2.1, 1.1, 0],
            [3.1, 1, 0],
            [1.8, 1.6, 0.84],
            [1.8, 1.6, -0.84],
        ]
    )


@pytest.mark.parametrize(("smiles", "kind"), [(PROPENE, "alkene"), (AMIDE, "amide")])
def test_graph_starts_tied_placement_respects_rotations(module, smiles, kind):
    r = module("planar_roles.roles")
    mol, g, [t] = r.parse(smiles)
    assert t == r.Role(kind, 0, 3, (1, 2), (5, 4))
    assert g["equivalent"][1] == g["equivalent"][2]
    x = propene()[: mol.n_atoms]
    for rot in [np.eye(3), np.diag([1.0, -1.0, 1.0]), np.roll(np.eye(3), 1, axis=1)]:
        y = x @ rot + np.array([10.0, -7.0, 0.8])
        assert r.assignment(t, y) == ((1, 2), 1.0)
        y[[1, 2]] = y[[2, 1]]
        assert r.assignment(t, y) == ((2, 1), 1.0)


def test_no_arbitrary_side_when_anchors_equivalent(module):
    r = module("planar_roles.roles")
    assert not r.parse(ETHENE)[2]
    assert not r.parse(PROPENE.replace("[H:2]", "[2H:2]"))[2]
    with pytest.raises(ValueError, match="index"):
        r.parse(PROPENE.replace("[H:2]", "[H:3]"))


@pytest.mark.parametrize(
    ("idx", "v", "why"),
    [
        (0, [1.34, 0, 0], "Degenerate"),
        (1, [0.7, 0, 0], "Collinear"),
        (1, [0, 0, -1], "Undefined"),
        (1, [-0.5, -1, 0], "Undefined"),
        (1, [np.inf, 1, 1], "Invalid"),
    ],
)
def test_no_ambiguous_installation(module, idx, v, why):
    r = module("planar_roles.roles")
    [site] = r.parse(PROPENE)[2]
    x = propene()
    x[idx] = v
    with pytest.raises(ValueError, match=why):
        r.assignment(site, x)


def test_contrast_is_odd_but_table_is_independent_of_anchor_order(module):
    r = module("planar_roles.roles")
    m = module("planar_roles.linear")
    e = module("planar_roles.encode")
    [t] = r.parse(PROPENE)[2]
    u = t._replace(anchors=t.anchors[::-1])
    h = np.random.default_rng(12).normal(size=(9, m.SIZE))
    w = np.full((m.SIZE, 2), 0.01)
    result = []
    for site in [t, u]:
        a = e.message(h, [site])
        delta = m.amplitudes(a, w)
        assert 0 < abs(delta[0, 0]) <= 0.04
        np.testing.assert_array_equal(m.amplitudes(-a, w), -delta)
        result.append(r.changes(9, [r.assignment(site, propene())[0]], delta[:, 0]))
    np.testing.assert_array_equal(*result)
    np.testing.assert_array_equal(m.amplitudes(np.ones((1, m.SIZE)), w)[0], [0.04, 0.08])
    assert np.count_nonzero(result[0]) == 2
    assert sum(result[0]) == 0


@pytest.mark.parametrize(
    ("indices", "amplitudes"),
    [
        ([(0, 1), (1, 2)], [0.02, 0.03]),
        ([(0, 0)], [0]),
        ([(0, 3)], [0.1]),
        ([(0, 1)], [np.nan]),
        ([(1, 2)], []),
    ],
)
def test_no_charge_alias(module, indices, amplitudes):
    with pytest.raises(ValueError):
        module("planar_roles.roles").changes(3, indices, amplitudes)


def test_singular_normal_matrix_has_one_trace_scaled_solution(module):
    m = module("planar_roles.linear")
    w, stats = m.regularize(np.ones((2, 2)), np.ones(2))
    np.testing.assert_allclose(w, [1 / 3, 1 / 3])
    assert stats["error"] < 1.0e-12
    with pytest.raises(ValueError, match="eligible"):
        m.regularize(np.zeros((2, 2)), np.ones(2))


def test_projection_includes_atomic_dipoles_and_fixed_mean_limit(module):
    m = module("planar_roles.linear")
    p = module("planar_roles.physical")
    x = propene()[:3]
    q = np.array([-0.2, 0.12, 0.08])
    mu = np.array([[0.01, 0.01, 0.0]] * 3)
    start = np.array([-0.18, 0.09, 0.09])
    row = dict(
        x=x,
        q=q,
        mu=mu,
        install=[[1, 2]],
        contrasts=[0.02],
        group="seed",
        uid="tiny",
        group_kind="amide",
    )
    h = np.ones((1, m.SIZE))
    design = np.random.default_rng(8).normal(size=(2, 7, 4))
    gram = design.transpose(0, 2, 1) @ design / 7
    d = m.summarize(row, h, start, gram)
    corrected = start + np.array([0, 0.02, -0.02])
    esp = np.sqrt(np.mean((design @ np.r_[corrected, 1.0]) ** 2, axis=1))
    mu_err = m.DEBYE * np.linalg.norm((corrected - q) @ x - mu.sum(0))
    np.testing.assert_allclose(d.errors(np.array([0.02])), [esp[0], mu_err, esp[1]])
    result = p.observe(row, h, start, gram, np.zeros((m.SIZE, 2)))
    np.testing.assert_array_equal(result[0], result[1])
    assert result[2, 0] == pytest.approx(0.01)
    np.testing.assert_allclose(result[2, 2:], d.errors(np.array([0.02])))
    assert (
        d.errors(d.oracle())[[0, 1]] ** 2 @ [0.25, 1.0]
        <= d.errors(np.zeros(1))[[0, 1]] ** 2 @ [0.25, 1.0] + 1.0e-12
    )


def test_swap_on_second_copy_does_not_modify_first(module, tmp_path):
    p = module("planar_roles.point")
    g, sites = p.encode.prepare(PROPENE)
    t = dict(
        sites=sites,
        q=np.zeros(9),
        z=g["z"].tolist(),
        bonds=g["pairs"].tolist(),
        change=np.array([0.02]),
    )
    x = propene()
    y = x + [0, 0, 5.0]
    y[[1, 2]] = y[[2, 1]]
    out = p.deck(t, x, y, tmp_path / "input")
    a, b = out["molecules"].values()
    assert a["q"][1:3] == [0.02, -0.02] and b["q"][1:3] == [-0.02, 0.02]
    assert not any(p.place(t, y, False)["q"])
    assert not any(t["q"])
    script = (tmp_path / "input/system.in").read_text()
    assert "pair_style coul/cut" in script and "run 0" in script and "polarize" not in script
    for coords in (y * 0.1, y * 10, y[:-1]):
        with pytest.raises(ValueError):
            p.place(t, coords)


def test_no_high_rank_mass_dependency(module):
    p = module("planar_roles.point")
    out = p.geometry(
        {"probe": dict(z=[14, 5, 5], q=[0.0, 0.0, 0.0], bonds=[[0, 1], [0, 2]])}, propene()[:3]
    )
    assert "2 atom types" in out
    masses = [float(t.split()[1]) for t in out.split("Masses\n\n")[1].split("\n\n")[0].splitlines()]
    np.testing.assert_allclose(masses, [10.81, 28.085], atol=0.02)
