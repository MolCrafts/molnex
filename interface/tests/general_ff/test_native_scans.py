"""Rigid scan geometry, term identity and output accounting, without a simulation."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def get(monkeypatch):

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
        "medium",
    ):
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(src))
    return importlib.import_module


@pytest.mark.parametrize("z,element", [(35, "Br"), (53, "I")])
def test_orientation_matches_requested_geometry_and_order(get, z, element):
    d = get("halogen_contacts.design")
    left = d.monomer("C" + element)
    right = d.monomer("CP")
    frames = []
    for angle in d.ANGLES:
        for radius in d.RANGES:
            pose = d.pose(left, right, z, angle, radius)
            assert pose["matched"]
            assert pose["nearest"] == pytest.approx(radius, abs=1.0e-10)
            n = len(left["z"])
            x = np.array(pose["x"])
            i, j = pose["sites"]
            u = x[n + j] - x[i]
            v = x[0] - x[i]
            np.testing.assert_allclose(
                np.dot(v, u) / (np.linalg.norm(v) * np.linalg.norm(u)),
                np.cos(np.deg2rad(angle)),
                rtol=0,
                atol=1.0e-12,
            )
            frames.append(x)
    f = np.stack(frames)
    np.testing.assert_allclose(f[:5, :n], np.broadcast_to(f[0, :n], f[:5, :n].shape))
    delta = f[:, n:] - f[:, n : n + 1]
    np.testing.assert_allclose(delta, np.broadcast_to(delta[0], delta.shape), atol=1.0e-12)
    assert not np.allclose(f[0, :n], f[5, :n])


def test_rerun_command_preserves_zero_and_thermo(get):
    t = get("native_scans.table")
    script = """thermo 1
thermo_style custom step pe ecoul
dump foo
run 0
unfix evaluate
variable isolated equal -0.42
variable interaction equal pe-v_isolated
print "Rigid interaction kcal/mol $(v_interaction:%.17g)"
"""
    modified = t.rerun(script)
    assert modified.splitlines()[-2:] == [
        "rerun poses.dump dump x y z box no",
        "unfix evaluate",
    ]
    assert modified.index("variable isolated equal -0.42") < modified.index("thermo_style")
    assert "ecoul v_interaction" in modified
    for old, new in (
        ("pe-v_isolated", "pe"),
        ("run 0", "run 2"),
        ("unfix evaluate", "unfix other"),
    ):
        with pytest.raises(ValueError):
            t.rerun(script.replace(old, new))


def test_dump_order_and_box_guard(get):
    t = get("native_scans.table")
    box = t.bounds(
        "test\n1 atoms\n1 atom types\n-5 5 xlo xhi\n-4 4 ylo yhi\n-3 3 zlo zhi\n\n"
        "Atoms # full\n\n1 1 1 0 0 0 0\n"
    )
    x = np.array([[[0.0, 1.0, 1.0], [0.3, 0.4, 0.5]], [[1.0, 2.0, 2.0], [0.2, 0.4, 0.6]]])
    x[1, 0, 0] += 1.2e-12
    text = t.dump(x, box)
    with t.mp.io.lammps.LammpsDumpReader(text.encode()) as reader:
        assert len(reader) == len(x)
        for i, frame in enumerate(reader):
            np.testing.assert_array_equal(frame.coords, x[i])
            np.testing.assert_array_equal(frame["atoms"]["id"], [1, 2])
            np.testing.assert_array_equal(frame.box.pbc, [False] * 3)
            assert frame.meta["timestep"] == i
    lines = text.splitlines()
    assert len(lines) == 22 and lines[12] == "1" and lines[10].startswith("2 ")
    for p in (np.inf, np.nan, 3.0, -3.0):
        x[0, 0, 2] = p
        with pytest.raises(ValueError):
            t.dump(x, box)


def test_grid_basis_and_ecp_contract(get):
    audit = get("halogen_contacts.audit")
    record = dict(
        basis=96,
        core=28,
        electrons=31,
        initial="default",
        level="standard",
        converged=True,
        energy=-4.0,
        gap=0.5,
        homo=-0.2,
        seconds=1.0,
        error=1.0e-12,
        cycles=5,
        grid=8,
        nonlocal_grid=4,
        rss_kib=1024,
    )
    with pytest.raises(ValueError):
        audit.check(record, [6, 53], True)
    right = dict(record, basis=123, electrons=34)
    audit.check(right, [6, 1, 1, 1, 53], True)
    for changes in (
        dict(core=0),
        dict(error=1.0e-6),
        dict(basis=122),
        dict(level="dense"),
        dict(converged=False),
        dict(homo=np.nan),
    ):
        with pytest.raises(ValueError):
            audit.check({**right, **changes}, [6, 1, 1, 1, 53], True)


def test_cross_summary_sign(get):
    axes = get("rank_cluster.explorer").axes
    row = dict(
        p2=-2.0,
        p0=3.0,
        b2=3.0,
        b0=7.0,
        p2_pol=-1.0,
        p0_pol=0.0,
        total_change=-2.0,
        permanent_change=1.0,
    )
    out = axes([row])
    assert out["cross"] == {"gain_loss": 1}
    assert out["mean_shift"] == {"total": -5.0, "static": -4.0, "induced": -1.0}
    with pytest.raises(ValueError):
        axes([{**row, "total_change": 0.0}])
