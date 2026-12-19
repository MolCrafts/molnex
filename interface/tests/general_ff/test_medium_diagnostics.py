"""Check data movement, statistical decisions and analytic limits independently of fitting."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from medium.host_stream import HostBatches
from medium.point_bounds import constraints, decompose, lower_bound, statistics
from medium.qm_metrics import REGISTERED, decisions, direct_interval, key, numpy_scores
from report import paired


def test_host_storage_and_offsets():
    def batch(row, caps):
        return {"row": row, "n": torch.tensor(caps)}

    host = SimpleNamespace(
        data={},
        device="cpu",
        train=np.arange(3),
        held=np.arange(3, 4),
        sizes=np.array([[2, 1], [3, 2], [4, 3], [2, 1]]),
        sentinel=4,
        batch=batch,
    )
    data = HostBatches(host, "cpu")
    rows = np.array([[0, 1, 4], [2, 3, 4], [3, 4, 4]])
    seen = []
    for i, entry in data.stream(rows, (8, 8), start=1):
        torch.testing.assert_close(entry["row"], torch.tensor(rows[i]))
        torch.testing.assert_close(entry["row"], data.batch(rows[i], (8, 8))["row"])
        seen.append(i)
    assert seen == [1, 2]
    assert not list(data.stream(rows, (8, 8), start=2, stop=2))
    with pytest.raises(ValueError, match="interval"):
        list(data.stream(rows, (8, 8), start=2, stop=1))
    for row in [[0, 4, 1], [-1, 1, 4], [4, 4, 4], [1, 1, 8], [2, 2, 4]]:
        with pytest.raises(ValueError):
            data.batch(row, (8, 8))


def test_registered_endpoint_needs_both_strictly_negative():
    pairs = {key(x, y): dict(replicates=4096, upper=[-1e-10, 0.0]) for x, y in REGISTERED}
    groups = {"primary": dict(molecules=576, paired=pairs), "stress": dict(molecules=160)}
    name = key(*REGISTERED[0])
    assert decisions(groups)[name] == {"esp": True, "dipole": False, "both": False}
    pairs[name]["upper"] = [-0.3, -0.1]
    assert decisions(groups)[name]["both"]
    pairs[name]["replicates"] = 64
    with pytest.raises(ValueError):
        decisions(groups)


def test_scaffold_resampling_matches_an_independent_calculation():
    idx = ["y", "x", "c", "d", "f"]
    y = np.random.default_rng(17).normal(size=(5, 2))
    evidence = paired(y, idx)
    np.testing.assert_allclose(
        direct_interval(y, idx), [evidence["lower"], evidence["upper"]], atol=1e-12, rtol=0
    )
    with pytest.raises(ValueError):
        direct_interval(y, ["a", "a", "b", "c", "d"])


def test_numpy_charge_shell_is_electron_density():
    x = np.zeros((1, 3))
    p = {k: np.array([[1.0, 0.0, 0.0]]) for k in ("1.0", "1.2", "1.6", "2.0")}
    d = {
        "core": np.ones(1),
        "shell_population": np.ones((1, 1)),
        "shell_inverse_width": np.ones((1, 1)) * 2,
        "dipole": np.zeros((1, 3)),
        "quadrupole": np.zeros((1, 3, 3)),
    }
    reference = {k: np.array([332.0637132991921 * 2 * np.exp(-2)]) for k in p}
    reference["dipole"] = np.zeros(3)
    np.testing.assert_allclose(numpy_scores(x, p, np.zeros(1), d, reference), 0, atol=1e-12)
    assert numpy_scores(x, p, np.zeros(1), None, reference)[0] > 80


def test_point_lower_bounds_distinguish_equivalence_and_reuse():
    a = np.eye(3)
    b = np.array([1.0, -0.5, -0.5])
    z = constraints([2, 3, 3])
    np.testing.assert_allclose(z.sum(0), 0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(z.T @ z, np.ones((1, 1)), rtol=0, atol=1e-13)
    assert lower_bound(a, b, 0, z)[0] < 1e-24
    assert lower_bound(a, b, 0, constraints([0, 0, 0]))[0] == pytest.approx(1.5)
    rows = [{"esp": (a, b)}, {"esp": (a, -b)}]
    fit = decompose(rows, [2, 3, 3], 0, {"b8m": np.zeros(3)}, "esp")
    assert fit["tied"] < 1e-24
    assert fit["static"] == pytest.approx(1.5)
    assert statistics([fit])["fraction_b8m_squared"]["reuse"] == pytest.approx(1)
    with pytest.raises(ValueError, match="Nested"):
        decompose(rows[:1], [0, 0, 0], 0, {"b8m": b}, "esp")
