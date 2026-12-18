"""Regression tests for geometry guards, native-frame projection and source localization."""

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


def test_tetrahedral_guard(module):
    g = module("geometry_audit.guard")
    text = "[C:1]([H:2])([H:3])([H:4])[H:5]"
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    assert not g.inspect(text, x)["flags"]
    x[1] = -x[2]
    assert "tetrahedron" in {v["reason"] for v in g.inspect(text, x)["flags"]}
    x[1] = 0.0
    with pytest.raises(ValueError, match="Coincident"):
        g.inspect(text, x)


def test_embedding_quarantine(module, monkeypatch):
    g = module("geometry_audit.guard")
    original = g.organic.structure("COCC=C(Cl)Cl")
    stable = g.structure("CO")
    assert not g.inspect(stable["smiles"], stable["x"])["flags"]
    assert not stable.get("requires_new_labels")
    # Inject a failure independently of the conformer sampled by MolPy.
    bad = np.array(original["x"]).copy()
    bad[7] = 2 * bad[0] - bad[1]
    monkeypatch.setattr(g.organic, "structure", lambda raw: dict(original, x=bad))
    with pytest.raises(ValueError, match="No stable"):
        g.structure(original["raw"], attempts=0)
    a = g.structure(original["raw"])
    b = g.structure(original["raw"])
    assert a["seed"] == b["seed"] and a["requires_new_labels"] and a["key"] == original["key"]
    assert not g.inspect(a["smiles"], a["x"])["flags"]
    np.testing.assert_array_equal(a["x"], b["x"])
    with pytest.raises(ValueError, match="bounded"):
        g.structure(original["raw"], attempts=True)


def test_project_and_tie(module):
    p = module("native_quadrupole.projection")
    a = module("axes")
    smiles = "[C:1](=[O:2])([H:3])[H:4]"
    feat = p.features(p.mapped_mol(smiles))
    z = [6, 8, 1, 1]
    recipe = a.recipes(np.asarray(z), feat["pairs"], feat["equivalent"], feat["node"])
    x = np.array([[0.0, 0.0, 0.0], [0.0, 1.2, 0.0], [0.94, -0.56, 0.0], [-0.94, -0.56, 0.0]])
    row = dict(
        smiles=smiles,
        z=z,
        bonds=[[0, 1], [0, 2], [0, 3]],
        recipe=recipe.tolist(),
        coeff=[[0.02, 0.03, 0.04, 0.05, 0.0] for _ in z],
    )
    reduced, adjusted, diag = p.fit(row, x)
    assert diag["changed"] > 0 and diag["posterior"] < diag["prior"]
    assert adjusted["coeff"][2] == adjusted["coeff"][3]
    np.testing.assert_array_equal(np.array(row["coeff"])[:, :2], np.array(adjusted["coeff"])[:, :2])
    assert p.fit(reduced, x)[2]["changed"] == 0 and p.fit(adjusted, x)[2]["changed"] == 0
    assert p.render(adjusted, x)["frames"]
    r = np.linalg.qr(np.random.default_rng(8).normal(size=(3, 3)))[0]
    moved = p.fit(row, x @ r + [1.0, 5.0, -1.0])[1]
    np.testing.assert_allclose(moved["coeff"], adjusted["coeff"], rtol=0, atol=1e-12)


def test_no_projection_if_representable(module, water):
    p = module("native_quadrupole.projection")
    row, x = water
    reduced, fitted, audit = p.fit(row, x)
    assert reduced == fitted == row and audit["changed"] == 0


def test_offsite_covariance(module, water):
    p = module("offsite_response.operator")
    t, x = water
    y = p.positions(x)
    np.testing.assert_allclose(y[[0, 2, 1, 4, 3]], p.positions(x[[0, 2, 1]]), atol=1e-14)
    rotation = np.linalg.qr(np.random.default_rng(78).normal(size=(3, 3)))[0]
    np.testing.assert_allclose(p.positions(x @ rotation + 2.0), y @ rotation + 2.0, atol=1e-13)
    assert np.allclose(y[3:].mean(0), [0, 0, p.SHIFT])
    params = (0.7, 0.2, 0.1, 0.4)
    padded = p.template(t, params)
    assert padded["q"] == t["q"] + [0.0, 0.0] and len(t["z"]) == 3
    with pytest.raises(ValueError, match="Degenerate"):
        p.positions(x[[0, 1, 1]])


def test_offsite_uses_the_full_difference_of_hydrogen_directions(module):
    p = module("offsite_response.operator")
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.75e-6, 0.0], [1.0, -0.75e-6, 0.0]])
    v = p.positions(x)
    np.testing.assert_allclose(v[3:], [[p.SHIFT, 0, p.WIDTH], [p.SHIFT, 0, -p.WIDTH]])
    x[:, 1] *= 0.5
    with pytest.raises(ValueError, match="Degenerate"):
        p.positions(x)
    x[2, 0] = -1.0
    x[2, 1] = x[1, 1]
    with pytest.raises(ValueError, match="Degenerate"):
        p.positions(x)


def test_offsite_symmetry_and_gradient(module, water):
    p = module("offsite_response.operator")
    b = module("offsite_response.capacity")
    t, x = water
    shells = [poses for _, poses, _ in p.placements(x, p.SEEDS[0])]
    inputs = p.inputs(t, x, shells)
    values = np.array([0.7, 0.2, 0.1, 0.4])
    u, response, checks, f = p.evaluate(inputs, values)
    assert f.shape == (4, 8, 15) and checks["minimum"] > 0
    assert response.shape == (4, 8, 8)
    np.testing.assert_allclose(u, np.diag(np.diag(u)), atol=1e-12)
    v = p.torch.tensor(values, requires_grad=True)
    _, r, h, *_ = p.training(*inputs, v)
    for action in b.group():
        np.testing.assert_allclose(
            action @ h.detach().numpy() @ action.T, h.detach().numpy(), atol=1e-12
        )
    loss = r.sum()
    loss.backward()
    delta = np.array([0.08, 0.01, -0.02, 0.03])

    def scalar(k):
        return p.evaluate(inputs, values + k * delta)[1].sum()

    np.testing.assert_allclose(
        delta @ v.grad.numpy(), (scalar(1e-5) - scalar(-1e-5)) / 2e-5, rtol=1e-6, atol=1e-8
    )


def test_source_placement(module, water):
    p = module("source_placement.placement")
    t, x = water
    tgt = p.displaced(t, [-0.08, 0.03, 0.09], "Q")
    templates, meta = p.assign(t, x, tgt)
    assert set(meta) == {"O", "H", "Q"}
    for name in meta:
        np.testing.assert_allclose(p.pack(templates[name], x), p.pack(tgt, x), atol=1e-12)
    assert t["q"] == templates["H"]["q"] == templates["O"]["q"] != tgt["q"]
    assert t["coeff"][1] == templates["O"]["coeff"][1] != templates["H"]["coeff"][1]
    assert t["coeff"][0][1] == templates["H"]["coeff"][0][1] != templates["O"]["coeff"][0][1]


def test_physical_nullspace_determines_fields(module, water):
    b = module("anchored_source.basis")
    fit = module("anchored_source.fit")
    g = module("offsite_response.operator")
    t, x = water
    target = b.core.displaced(t, [-0.08, 0.03, 0.09], "Q")
    old, _ = b.core.assign(t, x, target)
    coords = [q for _, q, _ in g.placements(x, g.SEEDS[1])]
    solutions = b.linear(t, x, target)
    objects, closest, null, sv = solutions
    assert sv[2] > 1e-4 > sv[3]
    assert null.shape == (8, 5) and np.linalg.norm(null.T @ closest) < 1e-12
    planted = np.arange(-2, 3) * 0.1
    chosen = b.advance(t, objects, closest + null @ planted)
    b.check(chosen, t, target, x)
    control, design, base = b.design(t, x, coords, solutions)
    truth = b.field(chosen, x, coords)
    assert np.linalg.norm(truth["U"] - base["U"]) > 1e-6
    np.testing.assert_allclose(b.core.pack(control, x), b.core.pack(chosen, x), atol=1e-12)
    for k in ("U", "T"):
        np.testing.assert_allclose(base[k] + design[k] @ planted, truth[k], atol=1e-12)
        solved = b.solve(
            *(
                b.torch.as_tensor(z, dtype=b.torch.float64)
                for z in (design[k], truth[k], base[k], 0.0)
            )
        )[0]
        np.testing.assert_allclose(solved.numpy(), planted, atol=1e-10)
    models, details = fit.train(x, old, coords, truth, compiler=False)
    assert models["U"]["q"] == models["T"]["q"] == t["q"]
    for k in ("U", "T"):
        assert len(details["fits"][k]["local"]) == 5
        assert np.linalg.norm(b.field(models[k], x, coords)[k] - truth[k]) < np.linalg.norm(
            base[k] - truth[k]
        )


def test_fingerprint_requires_distinct_physical_placements(module, water):
    p = module("liquid_triples.protocol")
    _, x = water
    y = np.stack([x, x + [0.0, 0.0, 3.1], x + [0.0, 3.2, 0.0]])
    assert p.fingerprint(y) == p.fingerprint(y[[2, 0, 1]][:, [0, 2, 1]] + 4.0)
    with pytest.raises(ValueError, match="gas range"):
        p.fingerprint(np.stack([x, x, x]))
    assert len(set(p.expected())) == 96


def test_independent_energy_outcomes_are_both_required(module):
    score = module("liquid_triples.score")
    keys = [str(i) for i in range(48)]
    rows = [dict(key=k, source="S") for k in keys]
    y = np.ones((6, 3, 3))
    reference = {k: dict(energy=[0.0, 0.0], fields=y.tolist()) for k in keys}

    def prediction(v):
        f = ((1.0 + v) * y).tolist()
        return dict(leading=v, full=v, fields=dict(U=f, T=f))

    models = {
        k: {arm: prediction(0.5 if arm == "U" else 1.0) for arm in score.p.ARMS} for k in keys
    }
    assert score.statistics(rows, reference, models)["passed"]
    for k in keys:
        models[k]["U"]["full"] = 1.2
    result = score.statistics(rows, reference, models)
    assert not result["passed"] and result["contrasts"]["U-C"]["decision"]["outcomes"] == [
        True,
        False,
    ]
    rows[-1]["source"] = "P"
    with pytest.raises(ValueError, match="pool"):
        score.statistics(rows, reference, models)


def test_replay_binds_the_recorded_geometry_without_reembedding(module, monkeypatch):
    panel = module("geometry_audit.panel")
    raw = "O"
    water = dict(
        raw=raw,
        smiles="[H:2][O:1][H:3]",
        key="[H][O][H]",
        z=[8, 1, 1],
        bonds=[[0, 2], [1, 0]],
        relax="MMFF94s",
    )
    xyz = [[0.0, 0.0, 0.0], [0.757, 0.0, 0.586], [-0.757, 0.0, 0.586]]
    water["x"] = xyz
    monkeypatch.setattr(panel.organic, "structure", lambda _: pytest.fail("Generated a new pose"))
    assert panel.replay(water) == 0.0
    for bad in (
        dict(z=[1, 8, 1]),
        dict(bonds=[[0, 1], [2, 1]]),
        dict(raw="N"),
        dict(x=xyz[:-1]),
        dict(key="N"),
    ):
        with pytest.raises(ValueError):
            panel.replay(dict(water, **bad))
