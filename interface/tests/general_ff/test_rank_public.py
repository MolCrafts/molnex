"""Ensure public comparisons preserve unordered pair weights and complete support."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):

    pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for key in (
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
        monkeypatch.syspath_prepend(str(root / key))
    return importlib.import_module


def test_duplicate_records_and_distance_contribution(api):
    report = api("rank_public.score").report
    # Pair 3 spans the first two and the final record. Pair 5 occurs once.
    ids = np.array([3, 3, 5, 8, 8, 3])
    names = [("a", "a"), ("a", "b"), ("b", "b")]
    target = np.array([-1.0, 1.0, 10.0, 50.0, 101.0, 110.0])
    diff = np.array([1.0, 2.0, 6.0, 3.0, 5.0, 3.0])
    models = dict(pol=target + 1, trial=target + diff)
    r = report(ids, names, target, models, tests=(("trial", "pol"),))
    m = r["metrics"]["trial"]
    assert r["pairs"] == 3 and r["rows"] == 6 and r["paper_rows"] == 4
    assert m["pair_mae"] == pytest.approx((2 + 6 + 4) / 3)
    assert m["pooled_mae"] == pytest.approx(diff.mean())
    assert r["paper"]["trial"]["pooled_mae"] == pytest.approx(3.0)
    assert r["contributions"]["trial"]["above"]["contribution"] == pytest.approx(
        (4 / 2 + 2 / 3) / 3
    )
    contrast = r["paired"]["trial-pol"]
    assert contrast["delta"][0] == pytest.approx(3.0)
    assert contrast["pairs"]["lower"][0] > 0 and contrast["monomers"]["lower"][0] > 0


def test_reject_misaligned_or_missing_scores(api):
    report = api("rank_public.score").report
    ids = np.array([0, 1, 2])
    names = [("u", "u"), ("u", "v"), ("v", "v")]
    target = np.array([1.0, 2.0, 3.0])
    models = dict(pol=target)
    for invalid in (target[:-1], np.array([1.0, 2.0, np.nan])):
        with pytest.raises(ValueError):
            report(ids, names, target, dict(models, trial=invalid), tests=())
    with pytest.raises(ValueError, match="unordered"):
        report(ids, [*names[:2], ("v", "u")], target, models, tests=())
    with pytest.raises(ValueError):
        report(ids, names[:-1], target, models, tests=())
