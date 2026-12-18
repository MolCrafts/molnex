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


@pytest.mark.parametrize("elements", [[1], [1, 8], [1, 6, 7, 8], [1, 6, 7, 8, 9, 15, 16, 17]])
def test_reduced_head_matches_dense(module, elements):
    r = module("split_readout.routed")
    k = r.k
    rng = np.random.default_rng(201)
    weights = rng.normal(size=(k.FEATURES, 3))
    z = np.tile(elements, 4)
    h = rng.normal(size=(len(z), 256))
    q = rng.normal(size=len(z))
    transform = dict(centers=rng.normal(size=(8, 256)), transform=rng.normal(size=(256, 8)) * 0.1)
    dense = k.arrays(z, q, h, transform)
    a = k.torch.tensor(dense)
    full = (
        k.coefficients(a[:, None], a[None, :], k.torch.tensor(weights), *k.constants()[1:])
        .numpy()
        .reshape(len(z), len(z), 4, 3)
    )
    for profile, branches in (("J", [0]), ("S", [0, 1]), ("P", [0, 2])):
        active = r.select(weights, transform, elements, profile)
        x = r.encode(z, q, h, elements, active)
        dims = r.sizes(elements, profile)
        assert active["parameters"].size == dims["coefficients"]
        assert x.shape == (len(z), dims["active"])
        assert not np.shares_memory(active["parameters"], weights)
        projected = r.pair(x, x, active["parameters"], profile)
        np.testing.assert_allclose(projected, full[:, :, :, branches], atol=1e-11, rtol=0)
        np.testing.assert_allclose(projected, projected.swapaxes(0, 1), atol=1e-11, rtol=0)
        if elements == [1, 8]:
            assert dims["coefficients"] == 312 * len(branches)


def test_bad_slice(module):
    r = module("split_readout.routed")
    for els in ([], [8, 1], [1, 1], [1, 14], [8, 26], [1.0], [True], [6, 35]):
        with pytest.raises(ValueError):
            r.subset(els)
    with pytest.raises(ValueError):
        r.sizes([1, 8], "P0")
    with pytest.raises(ValueError):
        r.pair(np.ones((3, 12)), np.ones((2, 12)), np.ones((78, 8)), "J")


def test_force_sign_in_component_report(module):
    m = module("split_readout.metrics")
    a = np.array([[3.0, 1.0, -2.0, 2.0], [3.0, 1.0, -2.0, 2.0]])
    output = m.quadratic(a, -0.8 * a, 0.2 * a)
    np.testing.assert_allclose(output["cross"], [-14.4, -14.4])
    np.testing.assert_allclose(output["opposing"], [1, 1])
    np.testing.assert_allclose(output["identity"], [0, 0], atol=1e-13)
    with pytest.raises(AssertionError):
        m.quadratic(a, -0.8 * a, 0.21 * a)


def test_composite_mesh_secants(module):
    import io

    c = module("split_readout.curves")
    b = c.pair_export
    a = np.array([0.3, 1.0, 4.8, 12.0, 4.2, 4.0, 0.9, 0.47, 0.09, -0.19, 0.32])
    y = np.array([-0.6, 6.0, 4.2, 12.0, 4.0, 10.0, 1.2])
    buf = io.StringIO()
    count = b.emit_curve(
        buf, "AB", a, y, b.REAL, taper=16.0, cut=19.0, evaluate=c.adjusted, refine_first=True
    )
    t = np.loadtxt(io.StringIO(buf.getvalue()), skiprows=4)
    assert t.shape == (count, 4)
    r, e, f = t[:, 1:].T
    assert e[-1] == f[-1] == 0
    assert not len(b._inconsistent(r, e, f))
    assert np.max(np.diff(r)) <= (b.CUT - b.INNER) / 2400 + 1e-12
    np.testing.assert_allclose(
        [e, f], c.adjusted(r, a, y, b.REAL, taper=16.0, cut=19.0), rtol=0, atol=1e-12
    )
    values = np.array([1.41, 2.72, 3.61, 4.25, 5.11, 5.50, 7.16])

    def value(r):
        return c.adjusted(r, a, y, b.REAL, taper=16.0, cut=19.0)

    h = 2e-5
    num = (value(values - h)[0] - value(values + h)[0]) / (2 * h)
    np.testing.assert_allclose(num, value(values)[1], rtol=2e-7, atol=2e-7)


@pytest.mark.parametrize("p,n", [("J", 312), ("S", 624), ("P", 624)])
def test_pack_contract_and_sliced_arrays(module, p, n):
    s = module("split_readout.sliced")
    elements = [1, 8]
    contract = s.contract(elements, p)
    assert contract["rank"] == 2
    assert contract["polarization"] is (p == "P")
    assert (contract["short"] is None) is (p == "J")
    assert len(contract["heads"]) == 1 + (p != "J")
    assert contract["parameters"]["coefficients"] == n
    arrays = dict(
        parameters=np.ones((78, n // 78)), centers=np.zeros((2, 256)), transform=np.zeros((256, 8))
    )
    assert s.validate(arrays, elements, p) is arrays
    for bad in (
        dict(parameters=np.ones((78, 12))),
        dict(transform=np.ones((256, 8), np.float32)),
        dict(centers=np.zeros((8, 256))),
        dict(parameters=np.full((78, n // 78), np.nan)),
        dict(other=np.ones(2)),
    ):
        with pytest.raises(ValueError):
            s.validate(dict(arrays, **bad), elements, p)


def test_subset_rejects_extra_files_and_aliases(module, tmp_path):
    s = module("split_readout.sliced")
    folder = tmp_path / "subset"
    w = folder / "weights" / "b8m"
    w.mkdir(parents=True)
    main = w / "z1.pt"
    main.write_bytes(b"1")
    (folder / "head.npz").write_bytes(b"2")
    (folder / "subset.json").write_bytes(b"3")
    m = dict(files={"b8m/z1.pt": None}, weight_bytes=2)
    s.contents(folder, m)
    stale = w / "z17.pt"
    stale.write_bytes(b"")
    with pytest.raises(ValueError):
        s.contents(folder, m)
    stale.unlink()
    main.unlink()
    main.symlink_to(folder / "head.npz")
    with pytest.raises(ValueError):
        s.contents(folder, m)


def test_no_cross_profile_changes_in_permanent_inputs(module, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    b = module("native_split_batch")

    def arrays():
        return ({"a": [1.0, 0.0], "b": "O"}, np.ones((2, 3, 4)), np.ones(3))

    rows = {p: arrays() for p in "JSP"}
    np.testing.assert_array_equal(b.agreement(rows), np.zeros(3))
    for key in range(3):
        d = arrays()
        if key == 0:
            d[0]["a"][1] = 0.1
        else:
            d[key].flat[0] += 0.1
        with pytest.raises(ValueError):
            b.agreement(dict(rows, P=d))
    with pytest.raises(ValueError):
        b.agreement(dict(J=rows["J"], S=rows["S"]))
