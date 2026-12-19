"""Guard sign conventions, redistribution, slicing and the stand-alone archive budget."""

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


def graph(module):
    packed = module("packed")
    generator = torch.Generator().manual_seed(130)
    nodes = torch.randn(8, 24, dtype=torch.double, generator=generator)
    edge = torch.randn(6, 6, dtype=torch.double, generator=generator)
    # Two components within a batch. Two leaves on the first are equivalent.
    pairs = torch.tensor([[0, 1], [2, 1], [1, 3], [4, 5], [5, 6], [6, 7]])
    q = torch.tensor([0, 0, 0, 1, -1, 0, 0, 0], dtype=torch.double)
    g = packed.packed_graph(nodes, edge, pairs, q, torch.tensor([0, 1, 0, 3, 4, 5, 6, 7]))
    g.update(
        owner=torch.tensor([0] * 4 + [1] * 4),
        n=torch.tensor([4, 4]),
        mask=torch.ones(8, dtype=torch.bool),
    )
    return g


def test_charge_sign_and_equivalence(module):
    m = module("compact_flow.model")
    g = graph(module)
    edge = torch.zeros((6, 2), dtype=torch.double)
    edge[0] = 0.1
    atom = torch.zeros((8, 2), dtype=torch.double)
    q = m.field(g, edge, atom)
    assert q[0, 0].item() == pytest.approx(-0.05)
    assert q[1, 0].item() == pytest.approx(0.1)
    torch.testing.assert_close(q[0], q[2])
    atom[:4, 0] = 0.1
    atom[:, 1] = 0.3
    torch.testing.assert_close(m.field(g, edge, atom), q)
    for k, n in enumerate((1, -1)):
        np.testing.assert_allclose(q[g["owner"] == k].sum(0), n)


def test_edge_reversal_for_interacting_features(module):
    m = module("compact_flow.model")
    g = graph(module)
    gen = torch.Generator().manual_seed(130)
    h = torch.randn((8, m.WIDTH), dtype=torch.double, generator=gen)
    flips = torch.tensor([False, True, False, True, True, False])
    swapped = g["pairs"].clone()
    swapped[flips] = swapped[flips].flip(1)
    alt = dict(g, pairs=swapped)
    sign = 1 - 2 * flips[:, None].double()
    shifts = torch.randn((8, 2), dtype=torch.double, generator=gen)
    for plus, width in ((False, m.WIDTH), (True, m.RICH)):
        a = m.features(g, h, plus)
        b = m.features(alt, h, plus)
        assert a.shape == (6, width)
        # Swapping a subset reorders the two index_add sums in the neighbor mean.
        tol = 1.0e-14 if plus else 0.0
        torch.testing.assert_close(b, a * sign, atol=tol, rtol=0)
        exact = dict(g, node=g["node"].round())
        reverse_exact = dict(alt, node=exact["node"])
        torch.testing.assert_close(
            m.features(reverse_exact, h, plus), m.features(exact, h, plus) * sign, atol=0, rtol=0
        )
        step = torch.randn((6, 2), dtype=torch.double, generator=gen)
        torch.testing.assert_close(m.field(g, step, shifts), m.field(alt, step * sign, shifts))


def test_gram_solution_including_constant_and_empty_motion(module):
    m = module("compact_flow.fit")
    rng = np.random.default_rng(130)
    x = torch.tensor(rng.normal(size=(180, 27)))
    y = torch.tensor(rng.normal(size=(180, 3)))
    stats = m.project.rhs(x, y)
    reg = 1.0e-3
    edge = m.edge_fit(stats, x.shape[1], reg)
    a = torch.vstack((x, -x))
    b = torch.vstack((y, -y))
    w, _ = m.project.solve(m.project.rhs(a, b), reg)
    torch.testing.assert_close(w[:-1], edge, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(w[-1], 0, atol=1.0e-12)
    with pytest.raises(ValueError, match="constant"):
        m.project.solve(m.project.rhs(x * 0, y), reg)
    with pytest.raises(ValueError, match="Invalid"):
        m.edge_fit(stats, x.shape[1], 0)


def test_tiny_subnet_dimensions_and_unsupported_inputs(module, tmp_path):
    a = module("compact_prior.archive")
    e = module("compact_response.encoder")
    for k, n in a.SIZES.items():
        assert a.params(a.skeleton(k)) == n
    prior = a.skeleton("prior")
    q = e.Physical(prior, "physical", [1, 6, 7, 8], 0, motion=False)
    assert a.params(q) == 936704 - 8 * 256
    assert not hasattr(q, "layers") and not hasattr(q, "sites")
    with pytest.raises(ValueError, match="Outside"):
        q({"z": torch.tensor([17])})
    with pytest.raises(ValueError, match="Unsupported"):
        e.Physical(a.skeleton("prior"), "shared", [1], 0)
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Changed"):
        a.load(path, "prior", "1" * 64)
