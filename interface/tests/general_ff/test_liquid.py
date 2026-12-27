"""Rigid molecule velocities, pressure, coordinate parsing and liquid statistics."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def mod(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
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
        monkeypatch.syspath_prepend(str(root / k))
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("liquid_check.structure")


def test_projected_velocities(mod):
    s = mod.s
    offsets = np.random.default_rng(33).normal(size=(s.N, 1, 3))
    x = offsets + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    v = s.rigid_velocity(x, 137)
    np.testing.assert_allclose(v, s.rigid_velocity(x + 12.0, 137), atol=1.0e-12, rtol=0.0)
    assert np.max(abs(v - s.rigid_velocity(x, 1137))) > 1.0e-3
    np.testing.assert_allclose((s.MASS * v).sum((0, 1)), 0.0, atol=1.0e-11)
    dx = x - np.roll(x, 1, axis=1)
    dv = v - np.roll(v, 1, axis=1)
    assert np.max(abs((dx * dv).sum(-1))) < 1.0e-12
    assert (v**2 * s.MASS).sum() * s.MVV2E / s.KB / s.T == pytest.approx(4371.0)
    assert s.N * 0.018015 / 6.02214076e23 / (s.BOX * 1e-10) ** 3 == pytest.approx(997.0)


def test_molecular_pressure(mod):
    s = mod.s
    a = np.zeros((s.N, 3, 13))
    a[:, :, 1] = np.arange(1, s.N + 1)[:, None]
    a[:, :, 2] = [1, 2, 2]
    a[:, :, 3] = [-1.0, 0.5, 0.5]
    x = a[:, :, 4:7]
    x[:] = np.array([[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    x += np.random.default_rng(34).random((s.N, 1, 3)) * s.BOX
    v = a[:, :, 7:10]
    v[:, :, 0] = 0.002
    # Equal/opposite intramolecular forces must contribute no molecular virial.
    a[:, 0, 10] = -4.0
    a[:, 1, 10] = 4.0
    t = np.zeros(len(mod.audit.THERMO))
    t[6] = s.BOX**3
    t[15] = s.N * s.MASS.sum() * 0.002**2
    t[2] = t[15] * s.MVV2E / 2
    t[16] = s.N * 4.0
    t[7] = t[16] * s.NKTV2P / (3 * t[6])
    t[14] = 2 * t[2] * s.NKTV2P / (3 * t[6])
    row = mod.audit.frame(a, x.copy(), t, [-1, 0.5, 0.5])
    assert row["pressure_atm"] < 1e-7
    assert row["net_force"] == 0.0
    t[14] += 1.0
    with pytest.raises(AssertionError):
        mod.audit.frame(a, x.copy(), t, [-1, 0.5, 0.5])
    t[14] -= 1.0
    x[1, 1, 0] += s.BOX
    with pytest.raises(ValueError, match="images"):
        mod.audit.frame(a, x.copy(), t, [-1, 0.5, 0.5])


def test_images_and_shells(mod):
    x = np.array([[[0.0, 1.0, 0.0], [29.0, 1.0, 0.0], [3.0, 1.0, 0.0], [15.0, 1.0, 0.0]]])
    c, w, m = mod.histogram(x, 30.0)
    assert c.sum() == 3 and list(c[0, [50, 150, 200]]) == [1, 1, 1]
    assert m.item() == 1.0
    assert w[0, 1] == pytest.approx(4.0)
    shifted = x.copy()
    shifted[0, 1] += [30.0, 0.0, -60.0]
    folded = mod.histogram(shifted, 30.0)
    for a, b in zip((c, w, m), folded, strict=True):
        np.testing.assert_allclose(a, b)
    assert np.sum(mod.rdf(c, 30.0, 4) * mod.SHELL) == pytest.approx(30**3 * 0.5)
    with pytest.raises(ValueError):
        mod.histogram(x, 23.0)


def test_production_window_and_offsets(mod):
    # Tiny two-site trajectory uses the real number of frames. The first
    # retained timestamp must exceed the warm-up boundary, including for MSD.
    t = np.zeros((4097, 17))
    t[:, 0] = np.arange(len(t)) * 64
    t[:1025, 3] = 1e8
    t[1025:, 3] = -8 * mod.s.N
    t[:, 14] = np.arange(len(t))
    x = np.zeros((1025, 2, 3))
    x[:, 1, 0] = 2.81
    x[:, :, 1] = np.arange(len(x))[:, None]
    x[:257, 0, 2] = 5.0
    out, info = mod.analyze(t, x)
    assert len(info) == 15 and info["all"]["samples"] == 3072
    assert info["first"]["frames"] == 384
    assert info["all"]["peak_A"] == pytest.approx(2.81)
    assert info["all"]["minimum_A"] == pytest.approx(2.81)
    assert info["all"]["pressure_atm"] == pytest.approx((1025 + 4096) / 2)
    assert info["block_01"]["pressure_atm"] == pytest.approx((1025 + 1280) / 2)
    assert info["block_12"]["pressure_atm"] == pytest.approx((3841 + 4096) / 2)
    assert info["all"]["oxygen_msd_4ps_A2"] == 0.0
    assert info["all"]["hvap_kcal_mol"] == pytest.approx(mod.s.KB * mod.s.T + 8)
    assert mod.aggregate([out, out])["all"]["frames"] == 1536
    assert mod.aggregate([out, out])["last"]["pressure_atm"] == info["last"]["pressure_atm"]
    with pytest.raises(ValueError):
        mod.analyze(t[:-1], x)


def test_unwrapped_dump_timestamps_and_identity(mod, tmp_path):
    file = tmp_path / "oxygen.dump"
    head = "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n729\nITEM: BOX BOUNDS pp pp pp\n"
    text = head + "0 30\n" * 3 + "ITEM: ATOMS id xu yu zu\n"
    text += "".join(f"{1 + 3 * i} {i} -1.0 0.1\n" for i in range(mod.s.N))
    file.write_text(text)
    one = list(mod.audit.trajectory(file, 30.0, 0, True))
    assert one[0][1][-1, 0] == mod.s.N - 1
    for broken in (text.replace("\n0\n", "\n1\n"), text + text):
        file.write_text(broken)
        with pytest.raises(ValueError):
            list(mod.audit.trajectory(file, 30.0, 0, True))
    file.write_text(text.replace("\n4 1 ", "\n1 1 "))
    with pytest.raises(ValueError, match="atom order"):
        list(mod.audit.trajectory(file, 30.0, 0, True))
    for invalid in (text.replace("pp pp pp", "pp ff pp"), text.replace("xu", "x")):
        file.write_text(invalid)
        with pytest.raises(ValueError):
            list(mod.audit.trajectory(file, 30.0, 0, True))
