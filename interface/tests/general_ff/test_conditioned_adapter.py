"""The one-time coordinate path must remain independent across templates."""

from __future__ import annotations

import pytest
import torch

from conditioned.adapter import Conditioned, neighbourhood
from conditioned.validate import dense, transforms
from medium.batch import pack
from medium.model import Medium
from packed import packed_graph
from reference import ELEMENTS


def graph(n):
    idx = torch.arange(n)
    node = torch.zeros(n, 24, dtype=torch.double)
    z = torch.tensor([6] + [1] * (n - 1))
    node[idx, [ELEMENTS.index(a) for a in z.tolist()]] = 1.0
    q = node[:, 12]
    q[0] = 1.0
    edge = torch.zeros(n - 1, 6, dtype=torch.double)
    pairs = torch.column_stack([idx[:-1], idx[1:]])
    data = packed_graph(node, edge, pairs, q, idx)
    return dict(data, x=torch.column_stack((idx.double(), (idx % 2) * 0.8, (idx % 3) * 0.22)), z=z)


def combined(n, m):
    a, b = graph(n), graph(m)
    return dict(pack([a, b]), x=torch.cat([a["x"], b["x"]]))


@pytest.mark.parametrize("n,m", [(1, 5), (70, 1), (7, 70), (11, 19)])
def test_packed_interactions_do_not_cross_molecules(n, m):
    g = combined(n, m)
    ids, live = neighbourhood(g)
    assert live.sum().item() == n * (n - 1) + m * (m - 1)
    assert torch.all(ids[:n] < n) and torch.all(ids[n:] >= n)


def test_charge_rotation_and_packing():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = Conditioned(Medium(profile="effective", depth=1, rank=8, tile=4).double()).double()
    a, b = graph(7), graph(3)
    g = combined(7, 3)
    expected = [dense(model, t) for t in (a, b)]
    q, q0 = model(g)
    torch.testing.assert_close(q, torch.cat([r[0] for r in expected]), atol=1e-12, rtol=0.0)
    torch.testing.assert_close(q0, model.parent(g)["effective"], atol=1e-12, rtol=0.0)
    assert abs(float(q.detach().sum()) - 2.0) < 1e-12
    assert max(transforms(model, a)) < 1e-12
    x = g["x"].clone()
    x[:7] = x[:7] * 1.12 + 5.0
    new, _ = model(dict(g, x=x))
    torch.testing.assert_close(q[7:], new[7:], atol=1e-12, rtol=0.0)
    assert not torch.allclose(q[:7], new[:7], rtol=0.0, atol=1e-13)
    q.square().sum().backward()
    assert all(v.grad is None for v in model.parent.parameters())
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all() for v in model.adapter.parameters()
    )


def test_parent_must_be_effective():
    with pytest.raises(ValueError):
        Conditioned(None)
