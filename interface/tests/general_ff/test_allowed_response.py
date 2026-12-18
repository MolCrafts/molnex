"""Independent checks on two-source supervision and paired contrasts."""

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


def test_companion_clashes_use_all_sites(module):
    c = module("allowed_response.contrast")
    x = np.zeros((8, 3, 3))
    x[:, :, 0] = np.arange(8)[:, None] * 3.0
    x[0, 1, 0] = 0.9
    x[1, 1, 0] = 2.1
    x[3, :, 0] = 8.0
    x[6, :, 0] = 17.401
    sets = [x] * 3
    joint, separate, cross, allowed = [c.filters(sets, k)[1] for k in c.ALL]
    assert joint.all()
    assert np.all(np.diag(separate)) and not np.diag(allowed).any()
    assert cross.sum() == 56 and allowed.sum() == 52
    assert not allowed[0, 1] and not allowed[3, 2] and allowed[4, 5] and allowed[5, 6]
    x[6, :, 0] = 17.399
    assert not c.filters(sets, "allowed")[1][5, 6]
    np.testing.assert_array_equal(separate & cross, allowed)
    np.testing.assert_array_equal(allowed, allowed.T)
    with pytest.raises(ValueError, match="support"):
        c.filters([np.zeros_like(x)] * 3, "allowed")


def test_irrelevant_entries_do_not_enter_norm(module):
    c = module("allowed_response.contrast")
    keep = ~np.eye(3, dtype=bool)
    target = np.ones((3, 3))
    y = target.copy()
    np.fill_diagonal(target, 1e12)
    np.fill_diagonal(y, -1e12)
    y[0, 1] = 3
    e = c.errors_for([y], [target], [keep])
    assert np.isclose(np.linalg.norm(e[0]), 2 / np.sqrt(6))


def test_two_factor_differences(module):
    c = module("allowed_response.evaluate")
    y = np.zeros((48, 2))

    def frames(value):
        return np.full_like(y, value)

    obs = dict(
        base=frames(3), joint=frames(2), cross=frames(1.5), separate=frames(1.2), allowed=frames(1)
    )
    d = c.compare(y, obs)
    assert d["passed"]
    np.testing.assert_allclose(d["factors"]["interaction"]["mean"], [0.3, 0.3])
    obs["allowed"][:16, 0] = 2.01
    assert not c.compare(y, obs)["passed"]
    with pytest.raises(ValueError, match="Unpaired"):
        c.compare(y, dict(obs, extra=frames(0)))
