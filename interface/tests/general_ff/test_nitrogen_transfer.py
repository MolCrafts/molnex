"""Test family weights, independent QM scoring conventions and paired directional response."""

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


def test_esp_and_vector_difference_use_the_same_qm_target(module):
    score = module("nitrogen_transfer.score")
    r = {
        "dipoles": [[3, 4, -2], [4, 4, -1]],
        "potentials": {"1.6": [[1, 2], [1, 0]], "2.0": [[1], [3]]},
    }
    q = {"dipole": [0, 0, -2], "1.6": [1, 0], "2.0": [2]}
    a, e = score.compare(r, q)
    np.testing.assert_allclose(
        a[:, 0], [5 * score.reference.DEBYE, np.sqrt(33) * score.reference.DEBYE]
    )
    np.testing.assert_allclose(a[:, 1:], [[np.sqrt(2), 1], [0, 1]])
    np.testing.assert_allclose(
        e[1], [4 * score.reference.DEBYE, 4 * score.reference.DEBYE, score.reference.DEBYE]
    )
    with pytest.raises(ValueError):
        score.compare(r, dict(q, **{"1.6": [1]}))


def test_reversal_uses_difference_of_residuals_then_projects(module):
    score = module("nitrogen_transfer.score")
    p = np.array([[1, 1, 0], [1, 2, 1]])
    q = np.array([[1, 4, -4], [1, 2, -2]])
    values = score.flip(p, q, [0, 0, -1])
    np.testing.assert_allclose(values, [[4, 5], [3, 3]])
    np.testing.assert_array_equal(score.flip(q, p, [0, 0, 1]), values)
    with pytest.raises(ValueError):
        score.flip(p, q, [0, 0, 2])


def test_family_weights_bootstrap_and_worsened_control(module):
    score = module("nitrogen_transfer.score")
    examples = []
    for n, band, v in zip([2, 10, 36], score.FAMILIES, [1, 3, 5], strict=True):
        for i in range(n):
            examples.append(
                dict(
                    group=(band, i),
                    band=band,
                    absolute=[[v, 1, 1], [v / 2, 1, 1]],
                    reversal=[[2, 3], [1.5, 3.1]],
                )
            )
    absolute = score.summarize(examples, False)
    assert not absolute["amide"]["eligible"] and not absolute["conjugated"]["passed"]
    both = absolute["macro"]
    assert both["n"] == 48 and both["passed"] and both["good"] == ["dipole_D"]
    assert both["metrics"]["dipole_D"]["mean"] == [3, 1.5]
    assert both["metrics"]["dipole_D"]["interval"] == [-1.5, -1.5]
    assert both["metrics"]["esp16"]["ties"] == 48
    r = score.summarize(examples, True)["macro"]
    assert r["good"] == ["normal_D"] and r["worse"] == ["vector_D"] and not r["passed"]
    assert score.summarize(examples, False) == absolute
    with pytest.raises(ValueError):
        score.summarize([*examples, examples[0]], True)


def test_inversion_filters_and_mirror_geometry(module):
    select = module("nitrogen_transfer.selection")
    x = np.array([[0.0, 0.0, 0.0], [1.32, 0, 0], [-0.42, 0.81, 0.39], [-0.48, -0.82, 0.35]])
    site = select.cn.Site("amide", 0, 1, 2, 3)
    y, t, n = select.invert(x, site)
    np.testing.assert_array_equal(y[:2], x[:2])
    delta = x[2:] - x[0]
    np.testing.assert_allclose(y[2:], x[2:] - 2 * (delta @ n)[:, None] * n, rtol=0, atol=1e-14)
    z, u, m = select.invert(y, site)
    np.testing.assert_allclose(z, x, atol=1e-12)
    np.testing.assert_allclose(t, -u)
    np.testing.assert_allclose(n, m, atol=1e-12)
    np.testing.assert_array_equal(x[:2], y[:2])
    assert abs(t) > 0.1


def test_cpu_slices_are_complete_and_disjoint(module):
    labels = module("nitrogen_transfer.labels")
    rows = [{"uid": i, "z": [1, 6, 8, 7] + [14] * (i % 3)} for i in range(31)]
    chunks = labels.parts(rows, 8)
    assert chunks == labels.parts(rows, 8)
    assert sorted(r["uid"] for chunk in chunks for r in chunk) == list(range(31))


@pytest.mark.parametrize(
    ("correction", "category"),
    [(-0.25, "short"), (0.10, "wrong"), (-1.0, "exact"), (-1.1, "overshoot"), (0.0, "unchanged")],
)
def test_response_checks_signed_direction_and_unchanged_tangent(module, correction, category):
    split = module("nitrogen_transfer.response").split
    err = [[3.0, 4.0, 1.0], [3.0, 4.0, 1.0 + correction]]
    result = split([0.0, 0.0, 1.0], err)
    assert result["category"] == category
    assert result["transverse_D"] == 5.0
    assert result["fraction"] == pytest.approx(-correction)
    other = split([0.0, 0.0, -1.0], err)
    assert other["category"] == category
    assert other["fraction"] == pytest.approx(-correction)
    err[1][0] += 0.01
    with pytest.raises(AssertionError):
        split([0.0, 0.0, 1.0], err)
