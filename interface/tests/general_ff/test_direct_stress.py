"""The isolated DIRECT test must keep stock energies and forces."""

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


def test_independent_stress_change(module):
    c = module("direct_stress.control")
    pos = np.zeros((729, 3, 13))
    raw = dict(
        pe=-10.0, permanent=-4.0, induction=-6.0, radial=0.0, pressure=-71.0, raw=-30.0, status="s"
    )
    changed = dict(raw, pressure=-1.0, raw=40.0)
    assert c.compare("D", raw, changed, pos, pos, -1.0)["passed"]
    for f in ["M", "S"]:
        assert not c.compare(f, raw, changed, pos, pos, -1.0)["passed"]
    assert not c.compare("D", raw, raw, pos, pos, -1.0)["passed"]
    assert not c.compare("D", raw, dict(changed, induction=-6.001), pos, pos, -1.0)["passed"]
    bad = pos.copy()
    bad[0, 1, -3] = 0.001
    assert not c.compare("D", raw, changed, pos, bad, -1.0)["passed"]
    with pytest.raises(ValueError):
        c.compare("D", raw, dict(changed, raw=40.2), pos, pos, -1.0)


def test_control_offsets(module):
    c = module("direct_stress.control")
    t = {k: dict(after=v) for k, v in zip(("S", "M", "D"), (2.0, 5.0, 3.0), strict=True)}
    assert c.differences(t) == {"M-S": 3.0, "D-S": 1.0, "M-D": 2.0}
    report = module("direct_stress.report")
    assert report.stats([-5.0, 3.0, 1.0, -1.0])["absolute"] == 5.0
    assert report.stats([-5.0, 3.0, 1.0, -1.0])["median"] == 0.0
