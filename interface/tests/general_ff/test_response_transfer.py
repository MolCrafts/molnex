"""Static identities for induced response and field damping."""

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


def inputs(d):
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.7, 0.1, 0.3],
            [3.0, 0.1, 0.3],
            [3.1, 0.9, 0.6],
            [1.0, 3.0, -0.5],
            [1.2, 2.4, 0.6],
        ]
    )
    ids = np.repeat(np.arange(3), 2)
    rng = np.random.default_rng(137)
    q = np.tile([-0.35, 0.35], 3)
    mu = rng.normal(size=x.shape) * 0.03
    raw = rng.normal(size=(6, 3, 3)) * 0.01
    quad = raw + raw.transpose(0, 2, 1)
    quad -= np.trace(quad, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    work = np.zeros((6, 6), bool)
    work[0, 1] = work[1, 0] = True
    return d.Frame(x, ids, q, mu, quad, work), np.array([0.8, 0.2, 0.75, 0.3, 1.2, 0.25])


def test_independent_field_and_permutations(module):
    d = module("response_transfer.decompose")
    f, a = inputs(d)
    rng = np.random.default_rng(14)
    u, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    i = np.array([3, 2, 5, 4, 1, 0])
    v = d.Frame(
        f.x[i] @ u + np.array([1.0, 2.0, 3.0]),
        np.array([1, 2, 0])[f.fragments[i]],
        f.q[i],
        f.dipole[i] @ u,
        u.T @ f.tensor[i] @ u,
        f.work[i][:, i],
    )

    def evaluate(frame, b):
        values = d.build(frame, b)
        shifted = d.build(frame, b * 1.1)
        one, by_site, res = d.independent(values)
        original = d.switch(values, shifted)[0]
        return np.r_[one, by_site, res, original]

    np.testing.assert_allclose(evaluate(f, a), evaluate(v, a[i]), atol=1e-10, rtol=0)
    r = d.build(f, a)
    e, leading, _ = d.independent(r)
    pairs = []
    for skip in range(3):
        m = f.fragments != skip
        fragments = np.unique(f.fragments[m], return_inverse=True)[1]
        g = d.Frame(f.x[m], fragments, f.q[m], f.dipole[m], f.tensor[m], f.work[m][:, m])
        y, delta, _ = d.independent(d.build(g, a[m]))
        pairs.append(y)
        assert abs(delta) < 1e-11
    assert e - sum(pairs) == pytest.approx(leading, abs=1e-10)


def test_shifts_and_positive_operators(module):
    d = module("response_transfer.decompose")
    v = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 13.0])
    assert d.contributions(v) == pytest.approx(dict(internal=3.0, field=4.0, coupling=6.0))
    with pytest.raises(ValueError):
        d.solve(np.diag([1.0, -1.0]), np.ones((2, 3)))
    with pytest.raises(ValueError):
        d.contributions(np.zeros(7))


def test_field_matches_independent_multipole_expression(module):
    import torch

    d = module("response_transfer.decompose")
    r = module("native_rank.reference")
    f, a = inputs(d)
    args = [
        torch.as_tensor(z, dtype=torch.float64)
        for z in (f.x[None], f.q, f.dipole[None], f.tensor[None], a)
    ]
    reference, h, _ = r.mutual(*args, torch.as_tensor(f.cross))
    block = d.build(f, a)
    np.testing.assert_allclose(block.local + block.coupling, h[0], atol=1e-12, rtol=0)
    y = d.solve(block.local + block.coupling, block.external)[0]
    assert -0.5 * y @ block.external == pytest.approx(float(reference[0]), abs=1e-12)


def test_water_expansion_is_rigid(module):
    s = module("water_fields.setup")
    a = np.random.default_rng(12).normal(size=(3, 3, 3))
    b = s.expand(a, 1.35)
    np.testing.assert_allclose(b[:, 0].mean(0), a[:, 0].mean(0), atol=1e-12)
    np.testing.assert_allclose(b[:, 2] - b[:, 1], a[:, 2] - a[:, 1], atol=1e-12)
    np.testing.assert_allclose(b[2, 0] - b[1, 0], 1.35 * (a[2, 0] - a[1, 0]), atol=1e-12)
    with pytest.raises(ValueError):
        s.expand(a, 0.8)


def test_cross_work_and_partner_order(module):
    c = module("water_fields.compare")
    f = np.arange(1, 19).reshape(2, 3, 3) * 0.001
    matrix = np.diag(np.arange(1, 10))
    v = c.receiver(f, matrix)
    assert v == pytest.approx(-c.d.ELECTRIC * sum(f[1].ravel()) * 0.001)
    assert c.receiver(f[::-1], matrix) == pytest.approx(v)
    with pytest.raises(ValueError):
        c.receiver(f[:1], matrix)
    fields = np.arange(9 * 9 * 3).reshape(9, 9, 3)
    groups = np.repeat(np.arange(3), 3)
    copy = c.partners(fields, groups, 1, [2, 0])
    np.testing.assert_array_equal(copy[0], fields[3:6, 6:].sum(1))
    np.testing.assert_array_equal(copy[1], fields[3:6, :3].sum(1))
