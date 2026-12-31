"""Guards for the cross-engine R1 comparison on stored outputs."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def check(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("molpy_check.compare")


def states(check):
    data = np.zeros((check.N, 13), dtype=np.float64)
    data[:, 0] = np.arange(1, check.N + 1)
    data[:2, 3] = [-0.1, 0.1]
    return data


def test_periodic_image(check):
    a = states(check)
    b = a.copy()
    b[99, 5] = 44.0
    b[21, 7] = 1.0e-4
    b[90, 12] = -0.002
    got = check.errors(a, b, [123.0, 0.5], [124.0, 0.75])
    assert got["position"] == 0
    assert got["kinetic"] == 0.25 and got["potential"] == 1.0
    assert got["velocity"] > check.LIMITS["velocity"]
    assert got["force"] == check.LIMITS["force"]
    assert got["force_rms"] == pytest.approx(0.002 / np.sqrt(check.N * 3))


@pytest.mark.parametrize("column", [0, 1, 2, 3, 4, 7, 12])
def test_bad_snapshot(check, column):
    a = states(check)
    b = a.copy()
    b[0, column] = np.nan if column >= 4 else 20.0
    if column == 3:
        b[1, column] = -20.0
    with pytest.raises((ValueError, AssertionError)):
        check.errors(a, b, [0.0, 0.0], [0.0, 0.0])


def test_mass_and_topology_survive_repacking(check, monkeypatch):
    prep = importlib.import_module("molpy_check.prepare")
    monkeypatch.setattr(prep, "N", 2)
    data = (
        "test\n2 atoms\n1 bonds\n1 atom types\n1 bond types\n"
        "0 44 xlo xhi\n0 44 ylo yhi\n0 44 zlo zhi\n\n"
        "Masses\n\n1 18\n\nAtoms # full\n\n1 1 1 -0.200 0 0 0\n"
        "2 1 1 0.200 1 0 0\n\nBonds\n\n1 1 1 2\n"
    )
    text = prep.replace(
        data,
        np.array([[43, 0, 0], [0.2, 0, 0]]),
        np.array([[-1, 0, 0], [0, 0, 0]]),
        np.array([[0, 0, 1.0], [0, 1.0, 0]]),
    )
    assert "1 1 1 -0.2 43 0 0 -1 0 0" in text
    restored = prep.mp.io.read_lammps_data(text.encode(), atom_style="full")
    np.testing.assert_array_equal(restored["atoms"]["charge"], [-0.2, 0.2])
    np.testing.assert_array_equal(restored["atoms"]["mass"], [18.0, 18.0])
    np.testing.assert_array_equal(restored["atoms"]["ix"], [-1, 0])
    np.testing.assert_array_equal(restored.coords, [[43.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    assert "Velocities\n\n1 0 0 1\n2 0 1 0\n\nBonds\n\n1 1 1 2" in text
    with pytest.raises(ValueError, match="identity"):
        prep.replace(
            data.replace("1 1 1 -0.2", "3 1 1 -0.2").replace("1 1 1 2", "1 1 3 2"),
            np.ones((2, 3)),
            np.zeros((2, 3)),
            np.ones((2, 3)),
        )


def test_wrong_table_is_refused(check, tmp_path):
    module = importlib.import_module("molpy_check.run_inside_molpy")
    (tmp_path / "system.data").write_bytes(b"wrong system")
    with pytest.raises(ValueError, match="Unexpected input"):
        module.setup(tmp_path)
