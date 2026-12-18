"""CPU tests for spherical densities, their reduction and native serialization."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

import packed


@pytest.fixture
def scripts(monkeypatch):
    base = Path(packed.__file__).parent
    for s in ("scaling", "routed", "interactions", "amoeba", "response", "penetration"):
        monkeypatch.syspath_prepend(str(base / s))
    return importlib.import_module


def test_unequal_and_coincident_exponents(scripts):
    k = scripts("spherical")
    a = np.geomspace(1e-5, 1500, 32)
    for f in (1, 1 + 1e-14, 1.0001, 1.25, 12.1, 40.0):
        b = a * f
        expected = np.array([k.precise_loss(1, x, y) for x, y in zip(a, b, strict=True)])
        np.testing.assert_allclose(k.overlap_loss(a, b), expected, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(k.overlap_loss(a, b), k.overlap_loss(b, a))
    for v in (0.0, 1e-8, 0.249999999999, 0.250000000001):
        x = np.array([3.0 + v])
        y = np.array([3.0 - v])
        np.testing.assert_allclose(
            k.overlap_loss(x, y), k.precise_loss(1, x[0], y[0]), rtol=0, atol=1e-14
        )


def test_core_collapse_symmetry_and_precomputed_grid(scripts):

    k = scripts("spherical")
    s = scripts("penetration_sites")
    z = [8, 1, 1]
    q = [-0.7, 0.35, 0.35]
    pop = [[2.0, 6.7], [0.65, 0], [0.65, 0]]
    width = [[30.0, 4.3011], [3.202, 1], [3.202, 1]]
    a = dict(s.compact(z, q, pop, width), z=z, b7s=q)
    b = dict(s.compact([1], [0.0], [[1.0]], [[3.20200001]]), z=[1], b7s=[0.0])
    np.testing.assert_allclose(a["core"], [6, 1, 1])
    np.testing.assert_allclose(a["grid"], [4.3, 3.2, 3.2])
    d = np.array([[[3.0], [2.0], [4.0]], [[40.0], [41.0], [39.0]]])
    result = k.evaluate(d, a, b)
    np.testing.assert_allclose(
        result, k.evaluate(d.transpose(0, 2, 1), b, a), rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(result[0], k.slow(d[0], a, b), rtol=0, atol=1e-10)
    np.testing.assert_allclose(result[1], 0.0, atol=1e-22)
    with pytest.raises(ValueError):
        k.evaluate(d, dict(a, grid=[2.0, 3.0, 4.0]), b)
    with pytest.raises(ValueError):
        k.cross_distances(np.zeros((1, 4, 3)), 3)
    with pytest.raises(ValueError):
        s.compact([1], [0.0], [[0.0, 1.0]], [[1.0, 2.0]])


def test_cross_distances_for_strided_batches_and_atom_order(scripts):
    spherical = scripts("spherical")
    x = np.random.default_rng(20).normal(size=(7, 12, 3))[:, ::-2]
    d = spherical.cross_distances(x, 2)
    np.testing.assert_allclose(
        d, np.linalg.norm(x[:, :2, None] - x[:, None, 2:], axis=-1), rtol=1e-14, atol=1e-14
    )
    np.testing.assert_array_equal(
        d, spherical.cross_distances(np.roll(x, -2, axis=1), 4).transpose(0, 2, 1)
    )
    with pytest.raises(ValueError):
        spherical.cross_distances(x, 6)
    x[1, 4, 2] = np.inf
    with pytest.raises(ValueError):
        spherical.cross_distances(x, 2)


def test_contact_grid_and_exact_shortest_distance(scripts):
    p = scripts("pair_panel")
    t = dict(x=[[0, 0, 0], [0, 0, 1], [1, 0, 0]], z=[8, 1, 1], smiles="[H:3][O:1][H:2]")
    p.orientations({"water": t})
    for j in range(3):
        for s in p.SCALES:
            entry = p.shift(t, t, j, s)
            a = np.array(t["left"][j])
            b = np.array(t["right"][j]) + [entry["shift"], 0.0, 0.0]
            r = np.linalg.norm(a[:, None] - b[None, :], axis=-1)
            radius = np.array([1.52, 1.2, 1.2])
            assert (r / (radius[:, None] + radius[None, :])).min() == pytest.approx(
                s, abs=1e-12
            )
            # Independent coordinate translation and relative displacement round differently.
            np.testing.assert_array_max_ulp(r.min(), entry["min_r"], maxulp=3)


def test_no_cloud_readout_or_payload_when_off(scripts, tmp_path):

    api = scripts("native_spherical")

    class Point:
        def direct(self, g):
            return torch.tensor([-0.8, 0.4, 0.4], dtype=torch.double)

        def __call__(self, g):
            raise AssertionError("Called disabled density head")

    smiles = "[O:1]([H:2])[H:3]"
    tables = {"w": api.predict_sites(smiles, Point(), False)}
    spec = dict(
        profile=api.PROFILE,
        components=[
            dict(
                species="w", smiles=smiles, xyz_A=[[0.0, 0.0, d], [0.0, 1.0, d], [1.0, 0.0, d]]
            )
            for d in (0.0, 3.0)
        ],
        electrostatics=dict(permanent_rank=0, penetration=False, polarization=False),
    )
    path = tmp_path / "test"
    info = api.store(spec, tables, path)
    assert info["engine_files"] == ["system.data", "system.in"]
    assert "exponent_inv_A" not in tables["w"] and "core_e" not in tables["w"]
    assert "hippo" not in (path / "system.in").read_text()
    with pytest.raises(FileExistsError):
        api.store(spec, tables, path)
    for entry in (
        dict(permanent_rank=1),
        dict(permanent_rank=False),
        dict(penetration=1),
        dict(polarization=True),
    ):
        with pytest.raises(ValueError):
            api.validate(dict(spec, electrostatics=dict(spec["electrostatics"], **entry)))
    spec["electrostatics"]["penetration"] = True
    with pytest.raises(ValueError):
        api.store(spec, tables, tmp_path / "invalid")
    tables["w"].update(core_e=[6.0, 1.0, 1.0], exponent_inv_A=[4.25, 3.25, 3.25])
    api.store(spec, tables, tmp_path / "cloud")
    assert (tmp_path / "cloud" / "system.prm").read_text().count("chgpen ") == 3
    cmd = (tmp_path / "cloud" / "system.in").read_text()
    assert "pair_style hippo include mpole/rspace" in cmd and "polar/rspace" not in cmd


def test_correct_independent_forces(scripts):
    k = scripts("penetration_forces")
    t = dict(q_e=[-0.8, 0.4, 0.4], core_e=[6.0, 1.0, 1.0], exponent_inv_A=[4.25, 3.25, 3.25])
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    xyz = np.concatenate([x, x + [0.1, 0.1, 2.5]])[None]
    for on in (False, True):
        e, f = k.gradients(xyz, t, t, on)
        checks = k.check(xyz, t, t, on, e, f)
        assert checks["finite_difference"] < 1e-6 and checks["two_forms"] < 1e-9
        f[0, 0, 0] += 1e-3
        with pytest.raises(ValueError):
            k.check(xyz, t, t, on, e, f)


def test_contact_uses_mapped_bonds_and_rejects_swapped_atomic_numbers(scripts):
    p = scripts("pair_panel")
    t = dict(x=[[0, 0, 0], [0, 0, 1], [1, 0, 0]], z=[1, 8, 1], smiles="[H:3][O:1][H:2]")
    with pytest.raises(ValueError):
        p.orientations({"bad": t})
    t.update(z=[8, 1, 1])
    p.orientations({"water": t})
    assert np.isfinite(t["left"]).all()
    np.testing.assert_allclose(t["left"][0][1], [0, 0, 0], atol=1e-14)
    np.testing.assert_allclose(t["left"][0][0], [-1, 0, 0], atol=1e-14)
