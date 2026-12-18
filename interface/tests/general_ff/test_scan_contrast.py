"""Bounds and atom-pair identity on the double angle comparison."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def c(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/general_ff"))
    return importlib.import_module("native_scans.contrast")


def test_exact_radial_bound(c):
    e = np.array([[[5, 2], [1, 2]], [[-1, -8], [-3, 0]], [[6, 4], [1, 3]]], dtype=float)
    elements = ["Br", "Br", "I"]
    b = c.bounds(e, elements)
    corrected = e - e.mean(axis=1, keepdims=True)
    assert b["ideal_pair"] == pytest.approx(abs(corrected).mean())
    sums = 0.0
    for sub in (e[:2], e[2:]):
        for j in range(2):
            vals = sub[:, :, j]
            sums += min(abs(vals - x).sum() for x in vals.ravel())
    assert b["ideal_element"] == pytest.approx(sums / e.size)
    assert b["ideal_element"] > b["ideal_pair"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_pure_angle_or_offset(c, sign):
    e = np.array([[[1.5], [sign * 1.5]]])
    b = c.bounds(e, ["Br"])
    assert b["locked_fraction"] == float(sign < 0)
    assert b["max_gain_element"] == float(sign > 0) * 1.5
    assert c.bounds(e * 0, ["Br"])["locked_fraction"] is None


def test_slices(c):
    records = [dict(key="x", family=1, element="I"), dict(key="y", family=2, element="Br")]
    qm = np.ones((2, 2, 5))
    reference = qm.copy()
    qm[0, 1, 2] = -2.0
    qm[1, 0, 2] = -1.0
    out = c.groups(records, reference, qm)
    assert out["3.30"]["direction"]["mae"] == 2.5
    assert out["I/3.30"]["energy"]["sign_errors"] == 1
    assert out["family1"]["direction"]["bias"] == pytest.approx(0.6)
    assert out["all"]["energy"]["worst"] == "x/130/3.30"
    assert out["Br"]["180"]["max_error"] == 2.0
    assert out["I"]["bounds"]["locked_fraction"] == 1.0


def test_reject_misaligned_pose_and_identity(c):
    poses = [dict(angle=a, distance=d) for a in c.ANGLES for d in c.DIST]
    r = dict(key="x", family=1, element="I", identity="abcdef", role="fit", poses=poses)
    q = dict(identity=r["identity"], role="fit", values=[0.0] * 10)
    ff = dict(q, values=[[1.0, 2.0, 3.0, 4.0]] * 10)
    nat = {k: [1.0] * 10 for k in c.METHODS}

    def joined():
        return c.join([r], {"x": q}, {"x": nat}, {"x": ff}, {"x": {}})

    rows = joined()
    assert len(rows) == 10
    rows[1], rows[0] = rows[0], rows[1]
    with pytest.raises(ValueError, match="misalignment"):
        c.summarize([r], rows, ["fit"], c.METHODS)
    q["role"] = "confirm"
    with pytest.raises(ValueError, match="partition"):
        joined()
    q["role"] = "fit"
    poses.reverse()
    with pytest.raises(ValueError, match="scan grid"):
        joined()


def test_wrong_shape_or_nan_rejected(c):
    for e in (np.zeros((1, 3, 5)), np.empty((0, 2, 5)), np.full((1, 2, 5), np.nan)):
        with pytest.raises(ValueError, match="paired angles"):
            c.bounds(e, ["Br"])
    with pytest.raises(ValueError, match="Incomplete"):
        c.metric([1], [np.inf], ["foo"])
