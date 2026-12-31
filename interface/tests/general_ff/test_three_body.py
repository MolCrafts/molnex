"""Invariant tests on synthetic trimers, without reference files or an MD executable."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):

    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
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
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(src))
    return (importlib.import_module("three_body." + k) for k in ("samples", "local", "metrics"))


def example(local):
    x0 = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.25, 0.93, 0.0]])
    x = np.vstack([x0, x0[[0, 2, 1]] + [3.0, 0.0, 0.0], x0 + [0.0, 3.0, 0.0]])
    data = {
        "smiles": "[O:1]([H:2])[H:3]",
        "z": [8, 1, 1],
        "bonds": [[0, 1], [0, 2]],
        "q_e": [-0.8, 0.4, 0.4],
        "alpha_A3": [0.8, 0.2, 0.2],
        "thole": local.induction.THOLE,
    }
    catalog = {"water": data}
    item = dict(geometry=x, labels=["water"] * 3)
    return item, catalog


def test_additive_and_one_body_cancellation(modules):
    source, local, _ = modules
    item, catalog = example(local)
    for reverse in (True, False):
        scores = []
        for label, names, x in source.subsets(item, catalog, reverse):
            q = np.array(catalog["water"]["q_e"] * len(names))
            ids = np.repeat(np.arange(len(names)), 3)
            i, j = np.nonzero(np.triu(ids[:, None] != ids[None, :], 1))
            scores.append((q[i] * q[j] / np.linalg.norm(x[i] - x[j], axis=-1)).sum())
        assert abs(scores[0] - sum(scores[1:])) < 1e-12


def test_native_convention_and_permutations(modules):
    source, local, _ = modules
    item, catalog = example(local)
    h = []
    for reverse in (True, False):
        y = []
        for _, names, x in source.subsets(item, catalog, reverse):
            tables = [catalog[k] for k in names]
            pred, checks = local.component(tables, x)
            rot = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
            moved = local.component(tables, x @ rot + np.arange(3))[0]
            np.testing.assert_allclose(pred, moved, atol=1e-12, rtol=0.0)
            assert pred[0] == pytest.approx(pred[1])
            assert checks["pivot"] > 0.0
            y.append(pred)
        h.append(y[0] - np.sum(y[1:], axis=0))
    np.testing.assert_allclose(*h, atol=1.0e-12, rtol=0.0)
    assert abs(h[0][0]) > 0.001


def test_templates_and_chemistry(modules):
    source, local, _ = modules
    item, catalog = example(local)
    rows = {}
    keys = source.graphs("01a", tuple("OHH" * 3), np.array(item["geometry"]), rows)
    assert len(set(keys)) == 1
    assert rows[keys[0]]["z"] == catalog["water"]["z"]
    with pytest.raises(ValueError, match="Topology"):
        source.graphs("02a", tuple("OHH" * 3), np.array(item["geometry"]), {})
    comment, symbols, xyz = source.decode(b"1\ntrimer 01a\nO 0 1 -0.02\n")
    assert (comment, symbols) == ("trimer 01a", ("O",))
    np.testing.assert_array_equal(xyz, [[0, 1, -0.02]])
    for row in (b"O 0 1", b"O 0 1 2 3"):
        with pytest.raises(ValueError, match="expected 4 fields"):
            source.decode(b"1\n\n" + row + b"\n")
    with pytest.raises(ValueError, match="coordinates"):
        source.decode(b"1\n\nF 1 2 3\n")


def test_unequal_crystal_bootstrap(modules):
    _, _, metric = modules
    y = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    p = np.stack([y * 0.75, y * 0.5, y * 0.0, y * 0.2, y])
    v = metric.score(y, p, np.array([0, 0, 0, 1, 1]))
    r = v["comparisons"]["p_minus_pol"]
    assert r["passes"] and v["crystals"] == 2
    assert r["change"][0] == pytest.approx(-0.75)
    assert r["intervals"][0] == pytest.approx([-1.125, -0.5])
    assert v["metrics"]["p"]["signs"] == 5
    assert v["metrics"]["zero"]["signs"] == 0
    assert v["metrics"]["direct"]["rmse"] == 0.0
    with pytest.raises(ValueError):
        metric.score(y, p * np.nan, np.arange(5))


def test_total_uses_direct_cluster_and_joint_resampling(modules):
    tuple(modules)
    trimer = importlib.import_module("three_body.reconstructed")
    z = np.zeros((4, 7))
    z[1:, :2] = [2.0, 3.0]
    z[0, :4] = [6.0, 9.5001, 0.0, 0.5]
    pair, full, bias = trimer.external(dict(raw=z, difference=z[0] - z[1:].sum(0)))
    np.testing.assert_array_equal(pair, [6.0, 9.0])
    assert full[1] == pytest.approx(9.5001)
    assert bias == pytest.approx(0.0001)
    z[0, 0] += 0.1
    with pytest.raises(ValueError, match="cancellation"):
        trimer.external(dict(raw=z, difference=z[0] - z[1:].sum(0)))
    models = ("p27", "p25", "p30", "pe", "s30", "se", "ff", "pol")
    e = np.zeros((len(models), 4))
    e[0] = [1.0, 2.0, 1.0, 0.0]
    e[1] = [4.0, 5.0, 4.0, 3.0]
    m = trimer.panel(e, np.array([1, 1, 1, 2]), models)
    assert m["n"] == 4 and m["crystals"] == 2
    assert m["comparisons"]["p27_minus_p25"]["intervals"][0] == pytest.approx([-3.0, -3.0])
    with pytest.raises(ValueError):
        trimer.panel(e[:, :3], np.array([1, 1, 1, 2]), models)
