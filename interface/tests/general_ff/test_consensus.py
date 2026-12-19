"""Static multiconformer charges and paired comparisons across two frames."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import export_system as api
from consensus.error_budget import ceilings, delta, explain
from consensus.project import kkt, objective, solve
from consensus.statistics_c8 import difference
from consensus.statistics_transfer import MODELS, summarize, tabulate


def example():
    rng = np.random.default_rng(211)
    labels = np.array([1, 4, 3, 4, 1, 1])
    charges = rng.normal(scale=0.12, size=(9, 5))[:, labels]
    charges += (1 - charges.sum(1, keepdims=True)) / 6
    return charges[0], charges[1:], rng.normal(size=(8, 6, 3)), labels


def test_projection_with_integer_charge_and_equivalences():
    q, table, x, ids = example()
    predicted = solve(q, table, x, ids)
    np.testing.assert_allclose(predicted, kkt(q, table, x, ids), atol=1e-12, rtol=0)
    np.testing.assert_allclose(predicted[[0, 0, 1]], predicted[[4, 5, 3]], atol=1e-13, rtol=0)
    assert abs(predicted.sum() - 1) < 1e-13
    rng = np.random.default_rng(55)
    delta = rng.normal(size=(50, 5))[:, ids]
    best = objective(predicted, q, table, x)
    for v in np.vstack((table, q, table.mean(0), predicted + delta - delta.mean(1, keepdims=True))):
        assert objective(v, q, table, x) >= best - 1e-12


def test_permutations_independent_rotations_and_origin():
    q, table, x, ids = example()
    old = solve(q, table, x, ids)
    rng = np.random.default_rng(45)
    frames = rng.permutation(8)
    atoms = rng.permutation(6)
    orientations = np.linalg.qr(rng.normal(size=(8, 3, 3)))[0]
    poses = x @ orientations + rng.normal(scale=100, size=(8, 1, 3))
    projected = solve(q[atoms], table[frames][:, atoms], poses[frames][:, atoms], ids[atoms] + 311)
    np.testing.assert_allclose(projected, old[atoms], atol=2e-12, rtol=0)


@pytest.mark.parametrize("n", [1, 5, 70])
def test_no_free_charge_direction(n):
    q = np.ones(n) / n
    table = np.tile(q, (2, 1))
    x = np.random.default_rng(n).normal(size=(2, n, 3))
    for f in (solve, kkt):
        np.testing.assert_allclose(f(q, table, x, np.zeros(n, dtype=int)), q, rtol=0, atol=1e-12)


def test_zero_moments_are_a_halfway_prior():
    q, table, x, ids = example()
    # Eliminate the dipole term to check the weighting without using the solver.
    repeated = np.repeat(x[:, :1], len(q), axis=1)
    np.testing.assert_allclose(
        solve(q, table, repeated, ids), 0.5 * (q + table.mean(0)), atol=1e-13, rtol=0
    )


@pytest.mark.parametrize(
    "failure", ["tie", "net", "one", "many", "invalid", "shape", "labels", "fractional"]
)
def test_malformed_ensemble(failure):
    q, t, x, ids = example()
    if failure == "tie":
        t[3, 0] += 0.1
        t[3, 4] -= 0.1
    elif failure == "net":
        t[2] += 0.001
    elif failure == "one":
        t, x = t[:1], x[:1]
    elif failure == "many":
        t, x = np.vstack([t, t]), np.vstack([x, x])
    elif failure == "invalid":
        x[4, 1, 1] = np.nan
    elif failure == "shape":
        x = x[:, :-1]
    elif failure == "labels":
        ids = ids.astype(float)
    elif failure == "fractional":
        t += 0.01
        q += 0.01
    with pytest.raises(ValueError):
        solve(q, t, x, ids)


@pytest.fixture
def coords():

    with api.scripts():
        from consensus import candidate, coordinates

        return candidate, coordinates


def test_alignment_removes_rigid_motion_but_preserves_chirality(coords):
    _, coord = coords
    heavy = np.asarray([True] * 4 + [False])
    x = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0.5]], float)
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    y = x @ rotation + 42.0
    y[-1] = [8, 0, 0]
    reflected = x * np.array([-1, 1, 1])
    assert coord.align_rmsd(x, y, heavy) < 1e-12
    assert coord.align_rmsd(x, reflected, heavy) > 0.1
    assert coord.diversity([6, 8, 7, 9, 1], [x, y, reflected]) == 2


class CounterModel:
    def __init__(self):
        self.calls = [0, 0]

    def features(self, g, reference):
        assert reference and "x" not in g
        self.calls[0] += 1
        return 9, torch.tensor([-0.8, 0.4, 0.4], dtype=torch.double)

    def adapter(self, g, h, q):
        assert h == 9
        self.calls[1] += 1
        return q * (1.0 + g["x"].square().mean() * 0.01)


@pytest.mark.parametrize("n", [0, 1, 2, 8])
def test_one_graph_pass_and_explicit_fallback(coords, n):
    candidate, coord = coords
    poses = [
        dict(
            seed=s,
            x=(np.eye(3) * (i + 1)).tolist() if i < n else None,
            reason=None if i < n else "embedding",
        )
        for i, s in enumerate(coord.SEEDS)
    ]
    model = CounterModel()
    g = dict(formal=torch.zeros(3), equivalent=torch.tensor([0, 1, 1]))
    v, d = candidate.evaluate(model, g, poses)
    assert d["fallback"] == (n < 2)
    assert d["first_fallback"] == (n == 0)
    assert d["views"] == n
    assert model.calls == [1, n]
    for k in ("mean8", "c8"):
        assert np.array_equal(v[k], v["b8m"]) == (n < 2)
    with pytest.raises(ValueError):
        candidate.profile(poses[::-1])
    poses[0]["reason"] = "invalid" if n else None
    with pytest.raises(ValueError):
        candidate.profile(poses)


def test_two_frames_one_vote_per_graph_and_no_one_metric_promotion():
    records = []
    for i in range(6):

        def frame(cost):
            return {"scores": {name: cost if name == "c8a" else [2.0] * 5 for name in MODELS}}

        records.append(
            dict(group=str(i), source=frame([0.0] * 5), target=frame([1.0, 3.0, 2.0, 2.0, 2.0]))
        )
    avg = summarize(records, "average")
    assert avg["count"] == 6
    assert avg["paired"]["c8a-minus-b8m"]["both"]
    assert not summarize(records, "target")["paired"]["c8a-minus-b8m"]["both"]
    np.testing.assert_array_equal(avg["metrics"]["c8a"]["mean"][:2], [0.5, 1.5])
    assert summarize(records[::-1], "average") == avg
    with pytest.raises(ValueError):
        summarize(records + [records[0]], "average")
    with pytest.raises(ValueError):
        tabulate(records)


def test_exact_zero_upper_bound_is_inconclusive():
    score = difference(np.array([[1.0, 2.0]]), np.array([[2.0, 2.0]]))
    assert score["upper"] == [-1.0, 0.0] and not score["both"]


def test_correction_alignment_and_squared_error_identity():
    # A net-neutral shift fixes one residual and increases the opposite one.
    q0 = np.zeros(2)
    shift = np.array([0.5, -0.5])
    x = np.array([[1.0, -1.0]])
    system = {"esp": (x, np.array([1.0])), "dipole": (x, np.array([-1.0]))}
    record = delta(system, q0, shift, [0.0, 2.0], [1.0, 1.0])
    result = explain([record])
    assert result["cosine"] == [1.0, -1.0]
    assert result["change"] == [-1.0, 3.0]
    assert result["opposed"] == [0.0, 1.0]
    zero = delta(system, q0, q0, [1.0, 1.0], [1.0, 1.0])
    assert explain([record, zero])["mean_error_after"] == [0.5, 1.5]
    assert explain([zero])["cosine"] == [0.0, 0.0]
    np.testing.assert_array_equal(q0, np.zeros(2))
    np.testing.assert_array_equal(shift, [0.5, -0.5])
    with pytest.raises(AssertionError):
        delta(system, q0, shift, [0.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="alignment"):
        explain([[[1.0, 1.0, -3.0, 5.0]] * 2])


def test_separate_bounds_are_nested_and_use_pooled_squared_errors():
    def row(scale):
        bound = dict(free=1.0, tied=2.0, static=4.0, peak=0.8, b8m=scale, c8a=6.0)
        return {"bounds": {"esp": bound.copy(), "dipole": bound.copy()}}

    rows = [row(6.0), row(14.0)]
    result = ceilings(rows)
    for metric in ("esp", "dipole"):
        np.testing.assert_allclose(result[metric]["fraction_b8m_mse"], [0.1, 0.1, 0.2, 0.6])
    rows[1]["bounds"]["esp"]["static"] = 8.0
    with pytest.raises(ValueError, match="ordering"):
        ceilings(rows)
