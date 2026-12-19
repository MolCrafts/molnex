"""Checks on the frozen gas scan, independent of DFT and the MPI engines."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def scan(monkeypatch):
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for d in (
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
        monkeypatch.syspath_prepend(str(src / d))
    return importlib.import_module("torsion_scan.common")


def test_right_hand_projection_and_radian_scale(scan):
    x = np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 2], [0.8, 0, 2]])
    info = dict(path=[1, 2, 3, 4], moving=[2, 3])
    f = np.zeros((len(scan.ANGLES), 4, 3))
    # Constant force in +y on atom 4 gives U = -0.8 sin(phi).
    f[:, 3, 1] = 1.0
    poses = np.repeat(x[None], len(f), axis=0)
    poses[:, 3, :2] = 0.8 * np.stack([np.cos(scan.ANGLES), np.sin(scan.ANGLES)], axis=1)
    m = Rotation.from_rotvec([0.5, 0.7, -0.4]).as_matrix()
    coords = poses @ m + [17.0, -5.0, 1.0]
    tau = scan.project(info, coords, f @ m)
    np.testing.assert_allclose(tau, 0.8 * np.cos(scan.ANGLES), atol=1e-13)
    np.testing.assert_allclose(
        scan.wrap(scan.angle(coords, info["path"]) - scan.ANGLES), 0, atol=1e-13
    )
    assert scan.diff(-poses[:, 3, 1], tau) < 2.0e-9
    assert scan.diff(-poses[:, 3, 1], -tau) > 1


def test_reject_changed_force_layout(scan):
    x = np.zeros((6, 3))
    with pytest.raises(ValueError, match="gradient"):
        scan.project({}, x, x.T)
    with pytest.raises(ValueError, match="gradient"):
        scan.project({}, x, x + np.nan)


@pytest.mark.parametrize("key", ["methanol-CO", "ethane-CC", "dme-CO", "ethanol-CC", "ethanol-CO"])
def test_frozen_scan_agrees_with_molpy(scan, key):

    pytest.importorskip("molpy")
    g = importlib.import_module("torsion_scan.geometry")
    info = g.molecule(key.split("-")[0], scan.PATHS[key])
    assert info["min_nonbonded_A"] > 2.0
    assert len(info["xyz"]) == 26


def test_native_schedule_only_replays_given_coordinates(scan):
    pytest.importorskip("molpy")
    d = importlib.import_module("torsion_scan.deck")
    script = (
        "boundary p p p\namoeba include mpole polar bond dihedral\nfix advance all nve\n"
        "thermo 1\ndump audit all custom 1 frames.dump id\nrun 0\nunfix advance\n"
    )
    out = d.schedule(script)
    assert "rerun poses.dump dump x y z box no" in out
    assert "mpole/rspace polar/rspace" in out
    assert "boundary f f f" in out
    assert not any(s.startswith("run ") for s in out.splitlines())
    with pytest.raises(ValueError):
        d.schedule(script.replace("run 0", "run 5"))
    with pytest.raises(ValueError):
        d.schedule(script.replace("run 0", "run 5\nrun 0"))


def test_centered_profiles_keep_auxiliary_evaluations_outside_metrics(scan):
    score = importlib.import_module("torsion_scan.score")
    angles = scan.ANGLES
    ref = dict(energy=np.cos(angles), torque=np.sin(angles))
    test = dict(energy=ref["energy"].copy() - 70.5, torque=ref["torque"].copy())
    test["energy"][24:] += 150.0
    test["torque"][24:] = 91.0
    v = score.scores(test, ref)
    for key in score.MEASURES:
        assert v[key] == pytest.approx(0.0, abs=1.0e-12)
    assert len(v["energy"]) == len(v["torque"]) == 24
    assert v["barrier"] == pytest.approx(2.0)
    test["energy"][0] += 0.5
    w = score.scores(test, ref)
    assert w["barrier_delta"] == pytest.approx(0.5)
    assert w["energy_mae"] == pytest.approx(23.0 / (24.0 * 24.0))
    test["torque"][3] *= -1
    with pytest.raises(ValueError):
        score.scores(test, ref)
