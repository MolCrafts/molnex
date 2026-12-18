"""Test the charge projection without trained weights or reference labels."""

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


def example(module):
    records = module("deformation.records")
    rng = np.random.default_rng(135)
    n = 8
    state = rng.normal(size=(n, 518)) * 0.05
    eq = np.array([0, 1, 1, 2, 3, 4, 5, 5])
    z = np.array([6, 1, 1, 6, 6, 7, 1, 1])
    edges = np.zeros((7, 6))
    edges[:, 0] = 1
    edges[2:5, 4] = 1
    bonds = np.array([[0, 1], [0, 2], [0, 3], [3, 4], [4, 5], [5, 6], [5, 7]])
    node = rng.normal(size=(n, 24))
    node[:, :12] = np.eye(12)[[2, 0, 0, 2, 2, 3, 0, 0]]
    state = state[eq]
    state[:, 0] -= state[:, 0].mean()
    graph = records.Graph(z, edges, bonds, node, eq, np.zeros((n, 4), int), state)
    w = dict(
        center=np.zeros(512),
        pcs=rng.normal(size=(512, 32)) / 100,
        length=np.zeros(396),
        cosine=np.zeros(532),
        all=rng.normal(size=406) * 0.03,
    )
    x = rng.normal(size=(5, n, 3))
    y = rng.normal(size=(5, 3))
    return graph, w, x, y


def test_preserve_equivalence_cap_and_partial_operators(module):
    tf = module("charge_projection.transfer")
    g, w, x, y = example(module)
    matrix = tf.design(g, w)
    assert matrix.shape == (8, 228)
    np.testing.assert_allclose(matrix.sum(0), 0, atol=1e-13)
    np.testing.assert_array_equal(matrix[1], matrix[2])
    np.testing.assert_array_equal(matrix[6], matrix[7])
    np.testing.assert_allclose(matrix[[1, 2, 6, 7]][:, tf.ids("pi")], 0, atol=1e-13)
    for scale in (1.0e-5, 100.0):
        q = tf.bounded(matrix @ np.full(228, scale))
        np.testing.assert_allclose(q.sum(), 0, atol=1e-13)
        assert abs(q).max() <= tf.LIMIT + 1e-13
    with pytest.raises(ValueError, match="Charge bounds"):
        tf.bounded(np.ones(8))
    with pytest.raises(ValueError, match="Bad static"):
        tf.bounded(np.full(8, np.nan))


def test_jacobian_updates_both_intramolecular_fields(module):
    from dataclasses import replace

    tf = module("charge_projection.transfer")
    g, w, x, y = example(module)
    baseline = tf.corrected(g, w, None)
    assert len(baseline.third) > 0 and len(baseline.remote) > 0
    dx = tf.field_jacobian(baseline, x)
    q = np.random.default_rng(135).normal(size=len(g.q))
    q -= q.mean()
    alternative = replace(baseline, charges=baseline.charges + q)
    np.testing.assert_allclose(
        tf.absolute(g, alternative, x) - tf.absolute(g, baseline, x), dx @ q, atol=1.0e-12, rtol=0
    )
    np.testing.assert_allclose(tf.field_jacobian(baseline, x + 9.0) @ q, dx @ q, atol=1e-11)
    assert abs(dx - x.transpose(0, 2, 1) * tf.DEBYE).max() > 1e-5


def test_compressed_normal_equations_and_new_table(module):
    op = module("charge_projection.operators")
    g, w, x, y = example(module)
    obs = op.make(g, w, x, y)
    assert op.verify(obs, g, w, x)["gap"] < 1e-10
    dense = op.direct(obs)
    np.testing.assert_allclose(op.measure(obs), dense.T @ dense, rtol=1e-10, atol=1.0e-10)
    gram = op.measure(obs)
    for name in op.tf.MODES:
        coef, report = op.solve(gram, name, 0.01)
        assert report["objective"] <= report["objective_base"]
        assert not np.any(np.delete(coef, op.tf.ids(name)))
    zero = np.zeros((op.tf.SIZE, 1))
    values = op.score(obs, zero)[0]
    assert values[0] == pytest.approx(np.linalg.norm(y - obs.neutral, axis=1).mean())
    assert not values[5]


def test_selection_never_splits_a_scaffold_across_roles(module, monkeypatch):
    p = module("charge_projection.population")
    monkeypatch.setattr(p, "FIT", 1)
    monkeypatch.setattr(p, "VALIDATE", 1)

    def row(group, uid, split="fit", net=0):
        return dict(uid=str(uid), net=net, split=split, group=group)

    prev = [row("A", 0)]
    entries = [
        row("A", 1),
        row("B", 2),
        row("B", 3),
        row("C", 4),
        row("D", 5, "dev"),
        row("E", 6, "historical"),
        row("F", 7, "dev", -1),
    ]
    first, hold = p.select(entries, prev)
    assert p.select(reversed(entries), prev) == (first, hold)
    assert {r["group"] for r in first} == {"A", "B", "C"}
    assert [r["pool"] for r in first] == ["old_fit", "extra_fit", "extra_dev"]
    assert [r["group"] for r in hold] == ["D"]
    assert all("pool" not in r for r in entries + prev)
