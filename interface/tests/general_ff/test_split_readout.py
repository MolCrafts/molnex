"""Checks with no dependence on cluster credentials or external molecule records."""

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


def test_representation(module):
    k = module("split_readout.kernel")
    rng = np.random.default_rng(515)
    z = np.tile(k.ELEMENTS, 15)
    h = rng.standard_normal((len(z), 256))
    q = rng.standard_normal(len(z))
    p = k.prepare(z, h)
    a = k.arrays(z, q, h, p)
    assert a.shape == (len(z), 24)
    np.testing.assert_allclose(a[:, :8].sum(1), 1)
    np.testing.assert_allclose(a[:, 8:16].sum(1), q)
    assert np.max(np.linalg.norm(a[:, 16:], axis=1)) <= 1.0
    order = rng.permutation(len(z))
    np.testing.assert_allclose(
        k.arrays(z[order], q[order], h[order], p), a[order], rtol=0, atol=1.0e-12
    )
    with pytest.raises(ValueError):
        k.prepare(z[z != 8], h[z != 8])
    for bad in ([7, 3], [8, 26], [], [1.1]):
        with pytest.raises(ValueError):
            k.channels(bad)


def test_smooth_and_conservative(module):
    k = module("split_readout.kernel")
    t = k.torch
    c = k.constants()[0]
    r = t.tensor(
        [0.0, 0.01, 1.2, 2.0, k.START - 1e-8, k.START, 4.75, k.STOP - 1e-6, k.STOP, 6.0],
        dtype=t.float64,
        requires_grad=True,
    )
    e, f = k.radial(r, c)
    assert t.isfinite(f).all() and t.all(f >= 0)
    assert not f[[0, -1, -2]].any()
    assert not e[[-1, -2]].any()
    for i in range(len(c)):
        (d,) = t.autograd.grad(e[:, i].sum(), r, retain_graph=True)
        t.testing.assert_close(d, -f[:, i], rtol=1e-12, atol=1e-13)


def test_dense_and_padded_reductions(module):
    f = module("split_readout.features")
    k = f.k
    rng = np.random.default_rng(23)
    z = rng.standard_normal((7, k.WIDTH))
    dx = rng.normal(size=(12, 3))
    dx[:, 0] += 3
    rad = np.linalg.norm(dx, axis=1)
    d = dict(r=rad, unit=dx / rad[:, None], n=np.array([12]), slices=np.array([[0, 3, 3, 4]]))
    args = f.pack(d, z, [0], f.cuts(d))
    result = k.design(*args).numpy()
    assert result.shape == (k.BATCH, 4, 1200)
    assert np.count_nonzero(result[1:]) == 0
    f.compare(d, z, [0], result[:1])
    with pytest.raises(ValueError):
        f.pack(d, z, [0] * (k.BATCH + 1), f.cuts(d))


def test_independent_controls(module):
    model = module("split_readout.linear")
    rng = np.random.default_rng(161)
    x = rng.standard_normal((72, 4, 31))
    y = rng.normal(size=(72, 4))
    j = rng.normal(size=y.shape)
    initial = rng.normal(size=(72, 4, 3))
    a = model.targets(y, j, initial)
    w, _ = model.solve(x, a)
    delta = model.null_test(x, w, initial)
    assert delta["change"] < 1e-9
    b = model.targets(y, j + x[:, :, 0], initial)
    v, _ = model.solve(x, b)
    np.testing.assert_allclose(w[:, 3:], v[:, 3:], rtol=0, atol=1e-11)
    assert abs(v[:, 0] - w[:, 0]).max() > 0.9
    # Static and mutual use the same permanent head. Only the requested
    # complement should have changed if the induction baseline changes.
    initial[:, :, 2] += 1
    u, _ = model.solve(x, model.targets(y, j, initial))
    np.testing.assert_array_equal(u[:, :2], w[:, :2])
    assert abs(u[:, 2] - w[:, 2]).max() > 0.01
    a[0, 0, 3] += 1
    with pytest.raises(ValueError):
        model.solve(x, a)


def test_signed_force_and_pose(module):
    mod = module("split_readout.labels")
    frame = dict(
        energy=10.0,
        forces=np.ones((4, 3)),
        force=[4] * 3,
        projection=[2] * 3,
        metric=[-1] * 3,
        terms=[1.0, 2.0, 3.0, 4.0],
        residual=0.0,
        reciprocity=0.0,
    )
    poses = [dict(pose=j, a="l", b="r", nearest=2 + j, shift=[j, 0, 0]) for j in range(3)]
    pair = dict(frames=[dict(**p, **frame) for p in poses])
    source = dict(values=[dict(**p, coulomb=10.0, terms=np.arange(1, 5) / mod.KCAL) for p in poses])
    values, _ = mod.verify_fields(pair, source)
    np.testing.assert_array_equal(values[0], [10.0, 4.0, 4.0, 4.0])
    pair["frames"][0]["pose"] = 2
    with pytest.raises(ValueError):
        mod.verify_fields(pair, source)
    pair["frames"][0].update(pose=0, force=[-4] * 3)
    with pytest.raises(AssertionError):
        mod.verify_fields(pair, source)
