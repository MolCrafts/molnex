"""The liquid measurements consume native output. No simulation is run by these tests."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def m(monkeypatch):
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
        "",
    ):
        monkeypatch.syspath_prepend(str(root / k))
    return importlib.import_module("polar_liquid.matched")


def test_pressure_is_molecular_and_in_atm(m):
    a = np.zeros((3, 17))
    a[:, 6] = [99.0, 100.0, 101.0]
    a[:, 3] = [1.0, 0.5, 0.0]
    a[1, 5] = 99.0
    a[1, 14] = m.s.NKTV2P / 2
    c = m.validation.pressure(*a)
    assert c["passed"] and c["error"] == 0
    a[1, 14] = -a[1, 14]
    assert not m.validation.pressure(*a)["passed"]


def test_mesh_bounds_on_energy_forces_and_pressure(m):
    a = np.zeros(17)
    forces = np.zeros((m.s.N, 3, 13))
    b = a.copy()
    b[3] = m.s.N * 0.000299
    b[5] = 2000
    b[14] = 2.0
    other = forces.copy()
    other[:, :, 10:13] = 0.00095
    d = m.validation.sensitivity(a, b, forces, other)
    assert d["passed"]
    assert d["rms"] == pytest.approx(0.00095)
    b[14] = 2.001
    assert not m.validation.sensitivity(a, b, forces, other)["passed"]
    b[14] = 0.0
    b[3] = m.s.N * 0.000301
    assert not m.validation.sensitivity(a, b, forces, other)["passed"]
    b[3] = 0.0
    other[0, 0, 10] = 0.0101
    d = m.validation.sensitivity(a, b, forces, other)
    assert d["rms"] < 0.001 and not d["passed"]


def test_grid_and_rigid_commands(m, tmp_path):
    src = m.validation.cells
    cfg = "pme-grid 64\npme-order 8\nppme-order 8\npolar-eps 1e-10\n"
    (tmp_path / "system.key").write_text(cfg)
    assert src.config(tmp_path, 64) == cfg
    assert src.config(tmp_path, 36) == "pme-grid 36\npme-order 7\nppme-order 7\npolar-eps 1e-6\n"
    (tmp_path / "system.in").write_text("units real\nneighbor 1.0 bin\nrun 1\n")
    text = src.program(tmp_path, 65536)
    assert "kspace" not in text
    assert "compute parts all pair amoeba" in text
    assert "c_parts[4] c_parts[5]" in text
    assert "neighbor 1.2 bin" in text
    assert "fix bodies all rigid/nvt molecule" in text
    assert text.endswith("restart 8192 restart.a restart.b\nrun 65536\n")
    with pytest.raises(ValueError, match="polar configuration"):
        (tmp_path / "system.in").write_text("run 1\n")
        src.program(tmp_path, 65536)


def test_matching_blocks_and_lag(m, monkeypatch):
    monkeypatch.setattr(m.s, "N", 4)
    t = np.zeros((1025, 17))
    t[:, 0] = np.arange(len(t)) * 64
    t[:513, 3] = 1e8
    t[513:, 3] = -32.0
    t[513:, 8:11] = [-22.0, -14.0, 4.0]
    t[:, 14] = t[:, 0]
    x = np.zeros((257, 4, 3))
    x[:, 1:, 1] = np.arange(1, 4) * 2.8
    x[:, 0, 0] = np.arange(len(x)) * 0.01
    x[:128] = 1e5
    data = m.split(t, x)
    assert data["thermo"][0, 0] == 32832
    assert data["counts"].shape == (128, 600)
    assert np.allclose(data["msd"], 0.16**2 * 3 / 16)
    rows = m.combine([data, data, data], True)
    assert rows["all"]["samples"] == 1536
    assert rows["all"]["frames"] == 384
    assert rows["block_08"]["samples"] == 192 and rows["block_01"]["frames"] == 48
    assert rows["all"]["pressure_atm"] == (32832 + 65536) / 2
    assert (
        rows["all"]["pressure_atm"]
        == (rows["first"]["pressure_atm"] + rows["last"]["pressure_atm"]) / 2
    )
    assert rows["all"]["hvap_kcal_mol"] == pytest.approx(8 + m.s.KB * m.s.T)
    assert rows["all"]["induction_kcal_mol"] == -3.5
    assert "induction_kcal_mol" not in m.combine([data], False)["all"]
    with pytest.raises(ValueError):
        m.split(t, x[:-1])
    t[-1, 0] += 1
    with pytest.raises(AssertionError):
        m.split(t, x)
    data["thermo"][-1, 8] += 1
    with pytest.raises(AssertionError):
        m.combine([data], True)


def test_replay_prefix(m, tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()

    def line(i):
        return str(i) + " 1" * 16 + "\n"

    for k in ("frames.dump", "oxygen.dump", "system.in"):
        (old / k).write_bytes(b"abc")
        (new / k).write_bytes(b"abc" if k == "system.in" else b"abcdef")
    (old / "log.lammps").write_text("header\n" + line(0) + line(64))
    (new / "log.lammps").write_text("different\n" + line(0) + line(64) + line(128))
    assert m.recovery.check(old, new, 64)["rows"] == 2
    (new / "frames.dump").write_bytes(b"ab")
    assert m.recovery.check(old, new, 64, True)["bytes"]["frames.dump"] == 2
    with pytest.raises(ValueError, match="dump prefix"):
        m.recovery.check(old, new, 64)
    (new / "frames.dump").write_bytes(b"abc")
    (new / "log.lammps").write_text(line(0) + line(64).replace("1", "2"))
    with pytest.raises(ValueError, match="Thermo"):
        m.recovery.check(old, new, 64)
    (new / "log.lammps").write_text(line(0) + line(128))
    with pytest.raises(ValueError, match="Missing"):
        m.recovery.check(old, new, 64)
    (new / "system.in").write_text("modified")
    with pytest.raises(ValueError, match="Input changed"):
        m.recovery.check(old, new, 64)


def test_process_invariance_and_guard(m):
    mpi = importlib.import_module("polar_liquid.mpi")
    t = np.zeros((2, 17))
    f = np.zeros((2, 2, 3, 13))
    # A rank-dependent discrepancy in the very first force must still fail at t=64.
    u = f.copy()
    u[0, 1, 0, -1] = 0.0011
    bad = mpi.compare(t, t, f, u)
    assert bad["force"] == pytest.approx(0.0011)
    assert bad["rms_force"] < 0.001 and not bad["passed"]
    r = t.copy()
    r[1, 14] = -0.051
    assert not mpi.compare(t, r, f, f)["passed"]
    r[1, 14] = 0.049
    r[0, 5] = 80000
    assert mpi.compare(t, r, f, f)["passed"]
    r[0, 3] = 0.01
    assert not mpi.compare(t, r, f, f)["passed"]


def test_mpi_replicates_include_slow_runs(m):
    mpi = importlib.import_module("polar_liquid.mpi")
    series = {
        (j, n): dict(loop_s=x / n, step_ms=1000 * x / n / 64, total_s=20 + x / n)
        for n in (1, 2, 4)
        for j, x in enumerate((7, 3, 2, 91))
    }
    report = mpi.summary(series)
    assert report["1"]["loop_s"] == dict(median=3, min=2, max=91)
    assert report["4"]["speedup"] == 4
    assert report["2"]["efficiency"] == 1
    assert report["2"]["total_s"]["median"] == 21.5
    del series[3, 2]
    with pytest.raises(KeyError):
        mpi.summary(series)
