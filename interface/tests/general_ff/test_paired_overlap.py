"""Verify the compact paired operator, observable separation and export safety."""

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


def test_wall_cross_distances_follow_table_order_and_validate_coordinates(module):
    wall = module("paired_overlap.wall")

    def table(z):
        n = len(z)
        return dict(
            z=z,
            category=[0] * n,
            blocks=[0],
            q=np.zeros(n),
            core=np.zeros(n),
            grid=np.ones(n),
            abcd=np.zeros((n, 1, 4)),
        )

    a, b = table([8, 1]), table([6, 1, 1])
    a["contact_readout"] = np.zeros((2, 3, 4))
    xyz = np.arange(15, dtype=float).reshape(5, 3)
    req = dict(a=a, b=b)
    values = wall.assemble(req, xyz)
    expect = np.linalg.norm(xyz[:2, None] - xyz[None, 2:], axis=2)
    np.testing.assert_allclose(values["d"], expect.ravel(), rtol=1e-15)
    np.testing.assert_array_equal(values["z"], [8, 8, 8, 1, 1, 1])
    np.testing.assert_array_equal(values["other"], [6, 1, 1, 6, 1, 1])
    for bad in (xyz[:-1], xyz[:, :2], np.full_like(xyz, np.nan), np.zeros_like(xyz)):
        with pytest.raises(ValueError):
            wall.assemble(req, bad)


def test_nonbonded_rotation_and_taper_preserve_rigid_monomers(module, monkeypatch):
    cases = module("nonbonded.fixtures")
    xyz = np.arange(15, dtype=float).reshape(5, 3) * 0.2
    record = dict(record=3621, left="a", right="b")
    monkeypatch.setattr(cases, "groups", lambda *a, **kw: [(record, xyz[None], None)])
    tables = {k: dict(q=np.zeros(n), net=0) for k, n in (("a", 2), ("b", 3))}
    monkeypatch.setattr(cases, "tables", lambda root: tables)
    coords = {tag: points for tag, points, *_ in cases.examples(None)}
    np.testing.assert_allclose(coords["rotated"], xyz @ cases.TURN + [1.2, -2, 0.3])
    far = coords["taper"]
    np.testing.assert_array_equal(far[:2], xyz[:2])
    np.testing.assert_allclose(np.diff(far[2:], axis=0), np.diff(xyz[2:], axis=0))
    assert np.linalg.norm(far[2:].mean(0) - far[:2].mean(0)) == pytest.approx(9.6)
    xyz[:] = 0
    with pytest.raises(ValueError):
        list(cases.examples(None))


def test_scaled_kernel_at_switches_and_origin(module):
    op = module("paired_overlap.kernel")
    size = np.array([2.4, 3.1, 3.9])[:, None]
    unit = np.array([0.0, 0.4, 0.67, 0.90, 1.0, 1.16, 1.36, 1.5])
    r = size * unit
    x = torch.tensor(r, requires_grad=True)
    v, f = op.radial(x, torch.tensor(size))
    a, b = op.basis(r, size)
    np.testing.assert_allclose(v.detach(), a, atol=3.0e-13, rtol=2.0e-14)
    np.testing.assert_allclose(f.detach(), b, atol=3.0e-13, rtol=2.0e-14)
    np.testing.assert_allclose(a[:, 2], 1.0, atol=1.0e-14)
    np.testing.assert_allclose(
        -torch.autograd.grad(v.sum(), x)[0], b.sum(-1), atol=3.0e-13, rtol=2.0e-14
    )
    assert not b[:, 0].any() and not a[:, -1].any() and not b[:, -1].any()
    np.testing.assert_allclose(a[:, -2], 0.0, atol=1.0e-50)
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            op.basis(bad, 3.0)
        with pytest.raises(ValueError):
            op.basis(2.0, bad)


def test_all_pairs_and_slice_exact(module):
    pilot = module("paired_overlap.pilot")
    k = module("split_readout.kernel")
    rng = np.random.default_rng(1131)
    z = np.array([1, 6, 7, 1, 6, 1])
    site = np.concatenate(
        [k.channels(z), k.channels(z) * rng.normal(size=(6, 1)), rng.normal(size=(6, 8))], axis=1
    )
    xyz = rng.normal(size=(6, 3))
    delta = xyz[None, 3:] + np.array([2.0, 0.0, 0.0]) - xyz[:3, None]
    r = np.linalg.norm(delta, axis=-1)
    d = dict(
        n=np.array([9]),
        slices=np.array([[0, 3, 3, 3]]),
        r=r.ravel(),
        unit=(delta / r[..., None]).reshape(-1, 3),
    )
    w = rng.normal(size=(k.FEATURES, 2)) * 0.01
    proj = dict(centers=rng.normal(size=(8, 256)), transform=rng.normal(size=(256, 8)))
    x = pilot.data.dense(d, site, [0], pilot.kernel.design)
    err = pilot.compare(d, site, [0], w, x, proj)
    assert max(err.values()) < 1.0e-6
    with pytest.raises(ValueError):
        pilot.kernel.expand(w[:, :1])


def test_changing_j_preserves_total_and_switch(module):
    train = module("paired_overlap.train")
    rng = np.random.default_rng(31)
    j, s, p = rng.normal(size=(3, 7, 4))
    base = dict(j72=j, s78=s, p78=p, rs78=s - j, rp78=p - j)
    x = rng.normal(size=(7, 4, train.k.FEATURES))
    w = rng.normal(size=(train.k.FEATURES, 2))
    out, err = train.corrections(base, x, w)
    assert max(err.values()) < 1.0e-10
    w[:, 0] = 0
    new, _ = train.corrections(base, x, w)
    for key in ("s", "p"):
        np.testing.assert_allclose(out[key], new[key], atol=1.0e-10)
        np.testing.assert_allclose(out[key + "_fixed"], base[key + "78"], atol=1.0e-10)
        np.testing.assert_allclose(
            out[key + "_move"] - base[key + "78"], out["j"] - j, atol=1.0e-10
        )
        assert not np.allclose(out["r" + key], new["r" + key])
    np.testing.assert_allclose(out["p"] - out["s"], p - s, atol=1.0e-10)
    w[:, 1] = 0
    both, _ = train.corrections(base, x, w)
    for name, ref in (("s", s), ("p", p), ("j", j)):
        np.testing.assert_allclose(both[name], ref, atol=1.0e-12)


def test_reject_unknown_or_overlapping_support(module):
    op = module("paired_overlap.export")
    a = np.array([0.2, 1.0, 2.7, 3.0, 3.1, 2.0, 1.4, 3.1, 0.3, 0.4, 0.5, 0.6])
    b = np.array([-0.2, 4.0, 3.6, 6.0, 3.5, 3.0, 1.7])
    for bad in (a[:11], np.r_[a, 0], a * np.nan):
        with pytest.raises(ValueError):
            op.adjusted(np.array([1.5]), bad, b, 332.0, taper=9.0, cut=12.0)
    with pytest.raises(ValueError):
        op.adjusted(np.array([1.5]), a, b, 332.0, taper=4.0, cut=12.0)
    x = np.linspace(1.4, 6.0, 13)
    u, f = op.adjusted(x, a, b, 332.0, taper=9.0, cut=12.0)

    def energy(y):
        return op.adjusted(y, a, b, 332.0, taper=9.0, cut=12.0)[0]

    h = 1.0e-5
    np.testing.assert_allclose(
        f, (energy(x - h) - energy(x + h)) / (2 * h), rtol=2.0e-7, atol=2.0e-7
    )
    assert np.isfinite(u).all()
