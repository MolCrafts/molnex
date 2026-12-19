"""Check independent reaggregation, whole-molecule bootstrap and static cross terms."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from conditioned.recheck import aggregate, bootstrap
from reference import COULOMB


def test_intervals_use_one_vote_per_scaffold():
    x = np.array([[-1.0, 0.5], [0.5, -4.0], [-1.0, -1.0]])
    a = bootstrap(x, ["a", "b", "c"])
    b = bootstrap(x[::-1], ["c", "b", "a"])
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        bootstrap(x, ["a", "b", "a"])
    with pytest.raises(ValueError):
        bootstrap(np.array([[0.0, np.nan]]), ["a"])


def test_positive_upper_endpoint_fails_gate():
    older = [2.0, 2.0, 2.0, 2.0, 2.0]
    newer = [1.0, 2.0, 1.0, 1.0, 1.0]
    rows = [dict(group=name, scores={"b8m": older, "matched": newer}) for name in "abc"]
    stats = {
        k: {name: v for name in ("mean", "maximum", "median", "p90")}
        for k, v in rows[0]["scores"].items()
    }
    interval = dict(
        mean=[-1, 0],
        lower=[-1, 0],
        upper=[-1, 0],
        better=[1, 0],
        both_better=0.0,
        replicates=4096,
        both=False,
    )
    expected = dict(count=3, metrics=stats, changes={}, paired={"matched-minus-b8m": interval})
    assert aggregate(rows, expected) == {"matched-minus-b8m": False}
    interval["both"] = True
    with pytest.raises(ValueError):
        aggregate(rows, expected)


def test_static_fragment_interaction(monkeypatch):
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for folder in ("scaling", "routed", "interactions", "penetration"):
        monkeypatch.syspath_prepend(str(src / folder))
    module = importlib.import_module("conditioned.dimer_transfer")
    first = dict(n=1, parent=[1.0], q=[1.0])
    second = dict(n=2, parent=[0.0, -1.0], q=[-0.5, -0.5])
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    fast = module.fixed_energy(np.array([[[2.0, 4.0]]]), first, second)[0]
    np.testing.assert_allclose(fast, [-COULOMB / 4.0, -3 * COULOMB / 8.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast, module.slow(x, first, second), rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        module.fixed_energy(np.ones((1, 2, 1)), first, second)
