"""Rigid volume derivatives, sign, symmetry and diagnostic release limits."""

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


def test_overlap_derivative_and_switch(module):
    op = module("radial_roles.overlap")
    r = torch.tensor(
        [0.0, 1.0e-10, 0.4, 1.5, 2.1, 4.25, 4.252, 5.0, 5.49, 5.50, 5.8, 20.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    val, force = op.radial(r, r.new_tensor(op.RATES))
    base, slope = op.basis(r.detach().numpy())
    np.testing.assert_allclose(base, val.detach().numpy(), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(slope, force.detach().numpy(), rtol=1e-13, atol=1e-14)
    (d,) = torch.autograd.grad(val.sum(), r)
    # The product rule subtracts two large terms of scale rate * value at r~0.
    # Use a roundoff bound for that subtraction. Test each analytic slope against
    # the independent NumPy expression above, including the origin.
    scale = 1 + (val.detach() * r.new_tensor(op.RATES)).sum(1)
    assert torch.all((d + force.sum(1)).abs() <= 20 * torch.finfo(d.dtype).eps * scale)
    np.testing.assert_allclose(base[3], 1.0)
    assert not slope[0].any() and not slope[-3:].any() and not base[-3:].any()
    for bad in (-0.0001, np.nan, np.inf):
        with pytest.raises(ValueError):
            op.basis(bad)


def test_analytic_table_symmetry_and_mask(module):
    op = module("radial_roles.overlap")
    rng = np.random.default_rng(982)
    left, right = [rng.normal(size=(n, op.k.WIDTH)) for n in (4, 3)]
    w = rng.normal(size=(op.k.FEATURES, 2))
    p = rng.normal(size=(4, 3, 3)) + [1.0, 2.0, 3.0]
    r = np.linalg.norm(p, axis=-1)
    u = p / r[..., None]
    expected = op.manual(left, right[:2], r[:, :2], u[:, :2], w)
    valid = np.ones(r.shape, bool)
    valid[:, 2] = False
    batch = [torch.from_numpy(z[None]) for z in (left, right, r, u, valid)]
    mat = op.design(*batch, *op.k.constants())[0].numpy()
    assert mat.shape == (4, 1200)
    np.testing.assert_allclose(mat @ w, expected, atol=1.0e-10, rtol=0.0)
    swapped = op.manual(right[:2], left, r[:, :2].T, -u[:, :2].transpose(1, 0, 2), w)
    np.testing.assert_allclose(
        swapped, expected * np.array([1, -1, -1, -1])[:, None], atol=1.0e-10, rtol=0.0
    )


def test_no_missing_factorial_controls(module):
    m = module("radial_roles.train")
    assert len(m.NAMES) == 8 and set(m.NAMES) == {
        b + x + l for b in ("60", "78") for x in ("r", "x") for l in ("C", "T")
    }
    assert m.MAIN == "78xC"
    with pytest.raises(ValueError):
        m.solve(np.zeros((1, 4, 1200)), np.zeros((1, 4, 7)))
