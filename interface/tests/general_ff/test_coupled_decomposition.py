"""Synthetic matched poses exercise the diagnostic, with no use of locked labels."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def model(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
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
        monkeypatch.syspath_prepend(str(root / d))
    return importlib.import_module("coupled_fit.decomposition")


def test_exact_cancellation_and_cross_term(model):
    d = model.decompose(np.zeros(3), np.array([-2.0, 1.0, 2.0]))
    assert d["total"]["rmse"] == 0.0
    assert d["permanent"]["rmse"] == pytest.approx(np.sqrt(3.0))
    assert d["cross"] == -6.0 and d["identity"] == 0.0
    assert d["different_sign"] == 1.0
    with pytest.raises(ValueError):
        model.decompose(np.zeros(4), np.ones(3))


def test_matched_correction_and_unexpected_change(model):
    rows = []
    for k, count in model.confirm.GROUPS[0][1].items():
        for i in range(count):
            rows.append(dict(left=str(len(rows)), right="common", category=k, face=bool(i % 2)))
    e = np.zeros((384, 3))
    f = np.zeros((384, 3, 3))
    v = dict(energy=e, force=f, ff=e, pol=e, f_ff=f, f_pol=f)
    for mode, prefix in model.BRANCHES.items():
        for version in ("60", "65", "78"):
            k = prefix + version + "r2"
            v[k] = e
            v["f_" + k] = f
            if version != "78":
                name = "shift" + version + "_" + mode
                v[name] = e - 1
                v["f_" + name] = f + np.array([0.0, 3.0, 4.0])
    j = dict(r2=e + 1, r2_joint=e, ff=e, pol=e)
    panels, checks = model.analyze(v, j, rows)
    assert max(checks.values()) == 0.0
    assert panels["category_P"]["frames"] == 144
    assert panels["near"]["frames"] == 384
    for b in panels["all"]["branches"].values():
        assert b["recovered"] == b["conflict"] == 1152 and b["fraction"] == 1.0
        assert b["shifted"] == [1.0, 5.0] and b["refit"] == [-1.0, -5.0]
    v["shift60_mutual"][0, 1] += 2 * model.LIMIT
    with pytest.raises(ValueError, match="penetration"):
        model.analyze(v, j, rows)
