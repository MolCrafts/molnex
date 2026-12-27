"""Topology and local multipole checks on deformed harmonic molecules."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for d in (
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
        monkeypatch.syspath_prepend(str(src / d))
    pytest.importorskip("torch")

    pytest.importorskip("molpy")
    return importlib.import_module


@pytest.mark.parametrize("name", ["water", "methane", "chloromethane", "cf4", "sulfide"])
def test_exact_flexible_axes(api, name):
    a = api("native_flexible.axes_native")
    f = api("native_flexible.fixtures")
    host = api("native_flexible.harmonic")
    req = f.sample(name, "P2")
    cfg, items, elements, terms, vel = f.export.decode(req)
    assert cfg["polarization"] and np.isfinite(vel).all() and len(items) == len(terms)
    smiles, xyz = items[name]
    info = api("nonbonded.identity").parse(smiles)
    inference = host.inference
    g = inference.graph(info["z"], inference.features(inference.mapped_mol(smiles)))
    recipe = a.axes.recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
    row = dict(
        recipe=recipe.tolist(),
        z=info["z"],
        coeff=np.random.default_rng(144).normal(size=(len(recipe), 5)).tolist(),
    )
    row["frames"] = a.encode(row)
    assert max(a.errors(row, xyz)) < 1e-12
    x = xyz + np.random.default_rng(78).normal(size=xyz.shape) * 0.04
    assert max(a.errors(row, x)) < 1e-12
    if name == "water":
        assert row["frames"][0]["axis"] == "bisector"
    if name == "methane":
        assert [s["axis"] for s in row["frames"]] == ["none", *["z"] * 4]


def test_unrepresentable_frame(api):
    a = api("native_flexible.axes_native")
    with pytest.raises(ValueError):
        a.encode(dict(recipe=[[a.axes.PAIR, 1, 2, 3]], coeff=[[1.0, 2.0]]))


def test_reject_malformed_host_terms(api):
    f = api("native_flexible.fixtures")
    for invalid in (
        "wrong_id",
        "repeat",
        "missing",
        "null",
        "partial",
        "linear",
        "negative",
        "extra",
        "dt",
        "step",
    ):
        r = f.sample("water", "P2")
        h = r["harmonic"]["water"]
        if invalid == "wrong_id":
            h["bonds"][0][1] = 5
        if invalid == "repeat":
            h["bonds"][1][:2] = [2, 1]
        if invalid == "negative":
            h["bonds"][0][2] = -1
        if invalid == "missing":
            h["angles"].clear()
        if invalid == "null":
            r["velocity_A_fs"] = None
        if invalid == "partial":
            r["velocity_A_fs"]["water"].pop()
        if invalid == "extra":
            h["dihedrals"] = []
        if invalid == "dt":
            r["timestep_fs"] = 1.0
        if invalid == "step":
            r["steps"] = True
        if invalid == "linear":
            r["templates"][0]["copies"][0] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
        with pytest.raises(ValueError):
            f.export.decode(r)


def test_harmonic_convention(api):
    a = api("native_flexible.reference")
    params = dict(
        instances=[dict(name="a", start_id=1)],
        harmonic={
            "a": dict(bonds=[[1, 2, 100.0, 1.0], [1, 3, 200.0, 1.0]], angles=[[2, 1, 3, 2.0, 60.0]])
        },
    )
    x = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0], [0.0, 1.0, 0.0]])
    e, g, r, t = a.internal(params, x)
    np.testing.assert_allclose(e, [1.0, 2.0 * (np.pi / 6) ** 2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(g.sum(0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.cross(x, g).sum(0), 0.0, atol=1e-12)
    np.testing.assert_allclose(t, [90.0])
    np.testing.assert_allclose(r, [1.1, 1.0])
    assert g[1, 0] == pytest.approx(-20.0)
