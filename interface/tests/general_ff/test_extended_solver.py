"""Numerical setting gates, paired timing and immutable physical controls."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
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
    pytest.importorskip("torch")

    pytest.importorskip("molpy")
    return importlib.import_module


def test_native_schedule(api):
    b = api("extended_solver.basis")
    assert len(set(b.POINTS)) == 65
    order = b.schedule(b.TARGET)
    assert len(order) == len(set(order)) == 60
    assert order == b.schedule(b.TARGET)
    for i in range(0, len(order), 2):
        a, c = order[i : i + 2]
        assert a[0] == c[0] and a[2] == c[2]
        assert {a[1], c[1]} == set(b.VARIANTS)
    with pytest.raises(ValueError):
        b.schedule([b.TARGET[0], b.TARGET[0]])
    with pytest.raises(ValueError):
        b.schedule(["benzene-P1-initial"])


def test_select_per_case(api):
    b = api("extended_solver.basis")
    cases = {k: dict(passed=True, errors=dict(total=1e-6)) for k in b.POINTS}
    symmetry = {k.removesuffix("-initial"): dict(passed=True) for k in b.TARGET}
    cases["ether-P1-reorder"]["passed"] = False
    cases["ether-S1-translate"]["errors"]["total"] = b.audit.LIMITS["total"]
    symmetry["butane-P0"]["passed"] = False
    accepted = b.accepted(cases, symmetry)
    assert set(b.TARGET) - set(accepted) == {
        "ether-P1-initial",
        "ether-S1-initial",
        "butane-P0-initial",
    }


def test_paired_repeats(api):
    a = api("extended_solver.audit")
    values = {
        "strict": dict(ms=[2, 60, 10], passed=True),
        "quick": dict(ms=[1, 10, 9], passed=True),
    }
    got = a.pair_summary(values)
    assert got["qualified"] and got["speedup"] == 2
    assert got["speedup"] != got["strict_ms"] / got["quick_ms"]
    values["quick"]["passed"] = False
    assert not a.pair_summary(values)["qualified"]
    for bad in ([1, 2], [0, 1, 2], [np.nan, 1, 2]):
        values["quick"]["ms"] = bad
        with pytest.raises(ValueError):
            a.pair_summary(values)
