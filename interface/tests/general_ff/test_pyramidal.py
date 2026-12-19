"""Check the parity, zero-plane limit and graph-only scalar for NH2 sites."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import NamedTuple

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


class Example(NamedTuple):
    family: str
    nitrogen: int
    heavy: int
    h1: int
    h2: int


AMIDE = "[N:1]([H:2])([H:3])[C:4]([H:5])=[O:6]"
AMINE = "[N:1]([H:2])([H:3])[C:4]([H:5])([H:6])[H:7]"
ENAMINE = "[N:1]([H:2])([H:3])[C:4]([H:5])=[C:6]([H:7])[H:8]"
IDX = Example("amide", 0, 3, 1, 2)


def xyz(height=0.06):
    return torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [-0.5, 0.9, height],
            [-0.5, -0.9, height],
            [1.35, 0.0, 0.0],
            [2.0, -0.9, 0],
            [2.1, 1.1, 0],
        ],
        dtype=torch.double,
    )


@pytest.mark.parametrize(
    ("smiles", "kind"), [(AMIDE, "amide"), (AMINE, "amine"), (ENAMINE, "conjugated")]
)
def test_eligible_sites_already_have_pair_basis(module, smiles, kind):
    o = module("pyramidal.observations")
    g, [s], rule = o.prepare(smiles)
    assert s == IDX._replace(family=kind)
    assert rule[0].tolist()[:2] == [o.axes.PAIR, 3]
    assert g["equivalent"][1] == g["equivalent"][2]


@pytest.mark.parametrize(
    "smiles",
    [
        AMIDE.replace("[H:2]", "[2H:2]"),
        "[N:1]([H:2])([H:3])[H:4]",
        "[N+:1]([H:2])([H:3])([H:4])[H:5]",
    ],
)
def test_no_unsupported_nitrogen(module, smiles):
    assert not module("pyramidal.chemistry_n").parse(smiles)[2]


def test_nonplanarity_polar_vector_and_reflection(module):
    d = module("pyramidal.geometry").directions
    x = xyz()
    p = d(x, [IDX])
    q = d(x, [IDX._replace(h1=2, h2=1)])
    torch.testing.assert_close(q.projection, -p.projection)
    torch.testing.assert_close(q.normal, -p.normal)
    torch.testing.assert_close(q.vector, p.vector)
    torch.testing.assert_close(p.vector[0, 2], x[1, 2] / x[1].norm())
    assert (p.vector[0, :2] == 0.0).all()
    for sign in [-1, 1]:
        mat = sign * torch.eye(3, dtype=x.dtype).roll(1, dims=0)
        y = x @ mat + torch.tensor([[0.3, 0.9, -1.1]])
        a = d(y, [IDX])
        torch.testing.assert_close(a.vector, p.vector @ mat)
        torch.testing.assert_close(a.projection, sign * p.projection)
    idx = torch.tensor([5, 2, 1, 3, 4, 0])
    mapped = IDX._replace(nitrogen=5, h1=2, h2=1)
    torch.testing.assert_close(d(x[idx], [mapped]).vector, p.vector)


def test_real_plane_is_continuous_and_differentiable(module):
    d = module("pyramidal.geometry").directions
    x = xyz(0.0).requires_grad_()
    p = d(x, [IDX])
    assert torch.count_nonzero(p.vector) == 0
    assert torch.autograd.gradcheck(lambda q: d(q, [IDX]).vector, (x,))
    upper = d(xyz(1.0e-10), [IDX]).vector
    lower = d(xyz(-1.0e-10), [IDX]).vector
    torch.testing.assert_close(upper, -lower)
    assert 0 < float(upper.norm()) < 1.0e-10


def test_local_polar_update_only_touches_the_requested_atom(module):
    d = module("pyramidal.geometry").directions
    p = d(xyz(), [IDX])
    mu = torch.ones((6, 3), dtype=torch.double)
    altered = p.apply(mu, torch.tensor([-0.12], dtype=torch.double))
    assert torch.equal(mu[1:], altered[1:])
    assert float(altered[0, 2]) < 1.0
    assert torch.all(mu == 1.0)
    with pytest.raises(ValueError, match="parameter"):
        p.apply(mu, torch.tensor([float("inf")]))
    with pytest.raises(ValueError, match="mapping"):
        d(xyz(), [IDX, IDX])
    with pytest.raises(ValueError, match="mapping"):
        d(xyz(), [IDX._replace(h1=9)])
    with pytest.raises(ValueError, match="Degenerate"):
        d(torch.zeros((6, 3)), [IDX])


def test_graph_only_head_with_zero_excitation_and_shared_molecule_weights(module):
    m = module("pyramidal.readout")
    rng = np.random.default_rng(5)
    rows = []
    params = [-0.12, -0.17, -0.04]
    for i, (k, value) in enumerate(zip(m.FAMILIES, params, strict=True)):
        for j in range(4):
            t = np.array([0.1, -0.4] if j == 0 else [(0.2 if j < 3 else 0.0)])
            rows.append(dict(kind=k, group=str(i * 4 + j), t=t.tolist(), y=(t * value).tolist()))
    hidden = rng.normal(size=(sum(len(r["t"]) for r in rows), m.o.WIDTH))
    data = m.assemble(rows, hidden)
    np.testing.assert_allclose(np.bincount(data.owner, weights=data.weight), 1.0)
    take = np.ones(len(data.t), dtype=bool)
    models, stats = m.solve(data, take)
    np.testing.assert_allclose(models["B"], params)
    assert stats["error"] < 1.0e-9
    assert m.evaluate(data, models, take)[0] == "B"
    assert (abs(m.infer([1], "A", data.family, None)) == 0.5).all()
    with pytest.raises(ValueError, match="features"):
        m.infer(models["C"], "C", data.family, None)
    with pytest.raises(ValueError, match="excitation"):
        m.slope(np.zeros(4), np.ones(4), np.ones(4))
    with pytest.raises(ValueError, match="family"):
        m.infer(models["B"], "B", np.array([-1]), None)
