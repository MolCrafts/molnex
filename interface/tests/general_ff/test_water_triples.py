"""Native water readout shape, physics and sampling invariants without external records."""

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


def test_reference_source_reproducibility(module):
    d = module("local_readout.design")
    x = np.array([[0.0, 0.0, 0.0], [0.76, 0.0, 0.58], [-0.76, 0.0, 0.58]])
    a, b = list(d.placements(x)), list(d.placements(x))
    assert len(a) == 3
    for (radius, group, n), (r, y, count) in zip(a, b, strict=True):
        assert n == count and radius == r and group.shape == (8, 3, 3)
        np.testing.assert_array_equal(group, y)
        np.testing.assert_allclose(np.linalg.norm(y[:, 0], axis=-1), r, atol=1e-13, rtol=0)
        assert np.linalg.norm(y[:, None] - x[None, :, None, :], axis=-1).min() >= 1.45
        for row in group:
            np.testing.assert_allclose(
                np.linalg.norm(row[:, None] - row[None, :], axis=-1),
                np.linalg.norm(x[:, None] - x[None, :], axis=-1),
                rtol=0,
                atol=1e-13,
            )


def test_whole_molecules_and_nearest_image(module):
    g = module("water_triples.geometry")
    template = np.array([[0.0, 0.0, 0.0], [0.76, 0.0, 0.58], [-0.76, 0.0, 0.58]])
    pos = np.array([[0.01, 0.2, 0.1], [0.01, 8.7, 0.1], [6.0, 0.1, 7.0], [8.01, 0.2, 0.1]])
    x = template[None] + pos[:, None, :]
    ids, values = g.nearby(x, 0, 10.0)
    assert ids == [0, 1, 3]
    np.testing.assert_allclose(
        values[:, 0], [[0.0, 0.0, 0.0], [0.0, -1.5, 0.0], [-2.0, 0.0, 0.0]], atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(values - values[:, :1], np.stack([template] * 3), atol=1e-13, rtol=0)
    with pytest.raises(ValueError):
        g.nearby(x, 4, 10.0)


def test_bootstrap_preserves_pairs_and_seeds(module):
    m = module("water_triples.metrics")
    x = np.array([[-1.0, 2.0], [1.0, -2.0]] * 24)
    rng = np.random.default_rng(57)
    report = m.difference(x, rng.integers(0, 8, (4096, 3, 8)))
    np.testing.assert_array_equal(report["upper"], [0.0, 0.0])
    np.testing.assert_array_equal(report["lower"], [0.0, 0.0])
    y = np.zeros((48, 2))
    values = {k: np.ones_like(y) for k in m.ARMS}
    values["joint"] *= 0.5
    result = m.describe(y, values)
    assert result["primary"]["passed"]
    values["joint"][:, 1] = 0.98
    assert m.describe(y, values)["primary"]["outcomes"] == [True, False]
    values["joint"][:16, 0] = 1.01
    assert not any(m.describe(y, values)["primary"]["outcomes"])
    with pytest.raises(ValueError):
        m.describe(y[:47], values)


def test_batched_fields_with_free_thole(module):
    import torch

    p = module("local_readout.physics")
    k = module("local_readout.calibrate")
    design = module("local_readout.design")
    x = np.array([[0.0, 0.0, 0.0], [0.76, 0.0, 0.58], [-0.76, 0.0, 0.58]])
    loc = torch.from_numpy(
        np.stack([np.concatenate([x, y]) for _, g, _ in design.placements(x) for y in g])
    )
    charge = torch.tensor([-0.8, 0.4, 0.4] * 2, dtype=torch.float64)
    rng = np.random.default_rng(137)
    dip = torch.as_tensor(rng.normal(size=loc.shape) * 0.03)
    q = torch.as_tensor(rng.normal(size=(*loc.shape, 3)) * 0.01)
    q = q + q.transpose(-1, -2)
    args = (loc, charge, dip, q)
    par = np.array([1.24, 0.23, 0.44])
    assert k.parity(args, par)["local"] < 1e-10
    tangent = torch.tensor(par, requires_grad=True)
    loss = p.training(*args, tangent)[1].square().sum()
    analytic = torch.autograd.grad(loss, tangent)[0].detach().numpy()

    def squared(params):
        return float(p.training(*args, torch.as_tensor(params))[1].square().sum())

    h = 1e-5
    diff = np.array([(squared(par + v) - squared(par - v)) / (2 * h) for v in h * np.eye(3)])
    np.testing.assert_allclose(analytic, diff, rtol=1e-7, atol=1e-8)
