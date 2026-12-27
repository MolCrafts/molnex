"""Validate parameter accounting, channel selection and activation-based projections."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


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


def test_frozen_weights_count_but_buffers_do_not(module):
    p = module("parameter_audit.count")
    m = torch.nn.Module()
    m.head = torch.nn.Linear(3, 4)
    m.head.bias.requires_grad_(False)
    m.tie = m.head
    m.register_buffer("cache", torch.ones(17))
    seen = set()
    stats = p.count(m, seen)
    assert stats["parameters"] == 16 and stats["buffers"] == 17
    assert stats["blocks"] == {"head": 16}
    with pytest.raises(ValueError, match="Shared"):
        p.count(m, seen)


def test_offsets_exposure_and_missing_elements(module):
    s = module("compression.sample")
    z = np.array([1, 6, 8, 1, 1, 7])
    sizes = np.array([2, 3, 1])
    graphs = np.array([1, 0])
    stats, ids = s.exposure(z, sizes, graphs)
    assert stats[1] == dict(atoms=3, graphs=2)
    assert stats[7] == dict(atoms=0, graphs=0)
    assert ids[6].tolist() == [1]
    assert s.gather(sizes, graphs).tolist() == [2, 3, 4, 0, 1]
    with pytest.raises(ValueError, match="Unknown"):
        s.exposure(z + 100, sizes, graphs)


def test_nonlinear_channel_reconstruction_matches_uncompressed_solve(module):
    p = module("compression.prune")
    rng = np.random.default_rng(126)
    x = rng.normal(size=(130, 20))
    y = x / (1.0 + np.exp(-x))
    y = np.column_stack([y, y[:, :4] * 3])
    a = rng.normal(size=(24, 11))
    g = y.T @ y / len(y)
    order = p.priority(g, a)
    assert sorted(order.tolist()) == list(range(24))
    for r in [8, 16, 20, 24]:
        use = order[:r]
        down, gap = p.reconstruct(g, a, use)
        z = y[:, use]
        penalty = p.RIDGE * np.trace(g) / len(g) * len(y)
        direct = np.linalg.lstsq(
            np.vstack([z, np.sqrt(penalty) * np.eye(r)]),
            np.vstack([y @ a, np.sqrt(penalty) * a[use]]),
            rcond=None,
        )[0]
        np.testing.assert_allclose(down, direct, atol=2e-7, rtol=1e-8)
        actual = np.linalg.norm(z @ down - y @ a) / np.linalg.norm(y @ a)
        # The Gram identity computes squared energies. At zero residual, taking
        # square roots magnifies roundoff to the square root of machine epsilon.
        assert gap**2 == pytest.approx(actual**2, abs=1.0e-14, rel=1.0e-11)
        assert actual <= np.linalg.norm(z @ a[use] - y @ a) / np.linalg.norm(y @ a) + 1.0e-11
        if r == 20:
            assert gap < 1e-5


def test_accounting_after_physical_resizing(module):
    p = module("compression.prune")
    medium = module("medium.model")
    model = medium.Medium(elements=(1, 6), depth=1).double().requires_grad_(False)
    plan = {}
    for i, z in enumerate((1, 6)):
        key = f"layer0_z{z}_32"
        plan[key + "_ids"] = np.arange(32)
        plan[key + "_out"] = model.backbone.layers[0].element.down[i, :32].numpy()
    plan["layer0_shared_128_ids"] = np.arange(128)
    plan["layer0_shared_128_out"] = model.backbone.layers[0].mixing[2].weight[:, :128].numpy().T
    plan["layer0_shared_128_fix"] = np.zeros(512)
    small = p.resize(model, plan, 32, 128)
    assert small.backbone.layers[0].element.down.shape == (2, 32, 512)
    assert model.backbone.layers[0].element.down.shape == (2, 256, 512)
    assert small.backbone.layers[0].mixing[0].weight.shape == (128, 512)
    expect = (256 - 32) * 2 * 1024 + (1024 - 128) * 1025
    assert (
        sum(v.numel() for v in model.parameters()) - sum(v.numel() for v in small.parameters())
        == expect
    )
