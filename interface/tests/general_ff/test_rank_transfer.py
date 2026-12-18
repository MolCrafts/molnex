"""Coverage, historical parity and coefficient conventions on independent transfer sets."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def suite(monkeypatch):

    pytest.importorskip("molpy")
    here = Path(__file__).resolve()
    src = here.parents[3] / "benchmarks/general_ff"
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
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(here.parent))

    return tuple(
        importlib.import_module("rank_transfer." + m) for m in ("coverage", "score", "replay")
    )


def test_disjoint_support_from_elements(suite):
    coverage, _, _ = suite
    used = np.array([True, True, True, True, False])
    supported = np.array([True, False, False, False, True])
    elements = [{1, 8}, {35}, {53}, {35, 53}, {6, 9}]
    masks = coverage.partitions(used, supported & used, np.arange(5), elements, supported)
    assert [v.sum() for v in masks.values()] == [3, 1, 1, 1]
    with pytest.raises(ValueError):
        coverage.partitions(used, supported & used, np.array([0, 0, 1, 2, 3]), elements, supported)
    with pytest.raises(AssertionError):
        coverage.partitions(used, supported & used, np.arange(5), elements, ~supported)


def test_dipole_only_matches_scalar_field(suite):
    _, _, r = suite
    # Single sites have no axial field. A nonzero axial dipole on the first site
    # points toward a positive point charge at x=3. A second atom defines x.
    import axes

    a = dict(
        q=[0.0, 0.0],
        z=[9, 1],
        smiles="[F:1][H:2]",
        recipe=[[axes.AXIAL, 1, 0, 0], [axes.NONE, 1, 1, 1]],
        coeff=[[0.0, 0.25, 1.0, 1.0, 1.0], [0.0] * 5],
    )
    b = dict(q=[1.0], z=[1], smiles="[H+:1]", recipe=[[axes.NONE, 0, 0, 0]], coeff=[[0.0] * 5])
    x = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])
    result = r.dipole(a, b, x)
    np.testing.assert_allclose(result, r.ELECTRIC * 0.25 / 9.0, atol=1.0e-11, rtol=0)
    np.testing.assert_allclose(result, r.dipole(a, b, -x), atol=1.0e-11, rtol=0)


def test_sharded_rows_keep_order_and_forbid_collision(suite):
    _, score, _ = suite
    y = {"x": np.full(5, np.nan)}
    owner = np.full(5, -1, int)
    live = np.array([True, False, True, True, True])
    arr = dict(x=np.array([10.0, 11.0, 12.0]), pos=np.array([0, 4, 3]), group=np.array([0, 0, 2]))
    score.put(y, owner, arr, 0, 2, 3, live)
    with pytest.raises(ValueError):
        score.put(y, owner, arr, 0, 2, 3, live)
    b = dict(x=np.array([3.0]), pos=np.array([2]), group=np.array([1]))
    score.put(y, owner, b, 1, 2, 3, live)
    np.testing.assert_array_equal(owner, [0, -1, 1, 2, 0])
    np.testing.assert_array_equal(y["x"], [10.0, np.nan, 3.0, 12.0, 11.0])
    with pytest.raises(ValueError):
        score.put(y, owner, dict(b, pos=np.array([-1])), 1, 2, 3, live)


def test_old_scores_and_coverage_are_locked(suite):
    _, score, _ = suite
    x = dict(rows=2, pairs=1, metrics={"cp": {"pooled_mae": 0.25}})
    assert score.verify(x, x, ("cp", "pol")) == 0
    with pytest.raises(ValueError):
        score.verify(x, dict(x, metrics={"cp": {"pooled_mae": 0.28}}), ("cp",))
    with pytest.raises(ValueError):
        score.verify(x, dict(x, metrics={}), ("cp",))
