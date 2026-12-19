"""Check endpoint preservation, signed contributions, and scaffold-weighted uncertainty."""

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


def test_mean_contribution_by_all_orders(module):
    from itertools import permutations

    m = module("capacity_tail.attribution")
    rng = np.random.default_rng(134)
    loss = rng.random((16, 2))
    expected = np.zeros((4, 2))
    for order in permutations(range(4)):
        p = 0
        for j in order:
            q = p | (1 << j)
            expected[j] += (loss[p] - loss[q]) / 24
            p = q
    actual = m.attribution_matrix().T @ loss
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    np.testing.assert_allclose(actual.sum(0), loss[0] - loss[-1], atol=1e-13)


def test_prediction_differences_are_signed_and_translation_free(module):
    m = module("capacity_tail.attribution")
    x = np.random.default_rng(134).normal(size=(6, 9, 3))
    init = np.tile([2.0, 0.0, 0.0], (6, 1))
    delta = np.zeros((6, 4, 3))
    delta[:, 1, 0] = -1.5
    result = m.score(init, delta, x, np.ones(9, bool))
    gain = m.attribution_matrix().T @ result
    np.testing.assert_allclose(gain[:, 0], [0, 1.5, 0, 0], atol=1e-12)
    np.testing.assert_allclose(result, m.score(init, delta, x + 42, np.ones(9, bool)), atol=1e-12)
    assert m.c.size([(1, 3), (3, 2), (2, 9), (5, 6)]) == 4 and not m.c.size([])


def test_only_first_valid_scaffold_kept(module):
    choose = module("response_population.population").choose

    def graph(name, q, bad=0):
        return dict(group=name, net=q, geometry={"frames": bad})

    assert choose(
        [graph("a", 2), graph("a", 0, 2), graph("a", -1), graph("a", 1), graph("b", 1)]
    ) == [False, False, True, False, True]


def test_paired_contrast_is_ordered_and_charge_balanced(module):
    m = module("deformation_check.additional")
    net = np.array([-1, -1, -1, 0, 0, 1])
    names = ["r1", "test"]
    x = np.ones((len(net), 2, len(m.score.METRICS)))
    x[:, 1, :] += net[:, None]
    result = m.contrast(x, net, names, [("test", "r1")])["test_vs_r1"]
    np.testing.assert_allclose(result["motion_D"]["ci95"], -1 / 3, atol=1e-12)
    assert result["first_D"]["worse_05"] == 1 and result["motion_D"]["better_05"] == 3
