"""Check identifiability and field bases without SCF files or engine calls."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def models(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for p in [root, root / "response"]:
        monkeypatch.syspath_prepend(str(p))
    return importlib.import_module("field_response.induced"), importlib.import_module(
        "response_verify"
    )


@pytest.fixture
def sites():
    x = np.array([[-0.15, -0.1, 0.3], [0.80, -0.1, 0.3], [-0.42, 0.80, 0.3], [1.5, 2.1, -0.1]])
    a = np.array([1.05, 0.19, 0.19, 2.12])
    return x, a


def test_atomic_derivatives_and_independent_operator(models, sites):
    m, ref = models
    x, a = sites
    op = m.Operator(x)
    k, d = op.solve(a)
    np.testing.assert_allclose(k[:3, :3], ref.solve(x, a)[0], atol=1e-13, rtol=0)
    np.testing.assert_allclose(k, k.T, atol=1e-13, rtol=0)
    assert np.linalg.eigvalsh(k).min() > 0
    h = 1.0e-5
    for j, u in enumerate(np.eye(len(x))):
        fd = (op.solve(a + h * u, False) - op.solve(a - h * u, False)) / (2 * h)
        np.testing.assert_allclose(d[j], fd, atol=1e-8, rtol=0)
    with pytest.raises(ValueError):
        m.Operator(x * 0.0)
    with pytest.raises(ValueError):
        op.solve(-a)


def test_multipole_axes_and_permutations(models, sites):
    m, _ = models
    x, a = sites
    order = [2, 3, 1, 0]
    rot, _ = np.linalg.qr(np.random.default_rng(137).normal(size=(3, 3)))
    basis = m.c.basis()
    np.testing.assert_allclose(
        basis.reshape(5, 9) @ basis.reshape(5, 9).T, np.eye(5), atol=1.0e-12, rtol=0.0
    )
    np.testing.assert_allclose(np.trace(basis, axis1=1, axis2=2), 0.0, atol=1.0e-12)
    transfer = np.zeros((8, 8))
    transfer[:3, :3] = rot.T
    transfer[3:, 3:] = np.einsum("nij,mij->nm", basis, rot.T @ basis @ rot)
    k, dk = m.Operator(x).solve(a)
    new, dnew = m.Operator(x[order] @ rot.T + np.array([3.0, 1.0, -2.0])).solve(a[order])
    np.testing.assert_allclose(new, transfer.T @ k @ transfer, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(dnew, transfer.T @ dk[order] @ transfer, atol=1.0e-12, rtol=0.0)


def test_rescale_ties_and_fit_loss_gradient(models, sites):
    m, _ = models
    x, a = sites
    op = m.Operator(x)
    target = op.solve(a, False)
    group = np.array([0, 1, 1, 2])
    p = np.array([0.9, 0.13, 0.13, 2.1])
    start, shift = m.rescale(op, p, target)
    assert shift > 0.0 and start[1] == start[2]
    assert abs(m.isotropic(op.solve(start, False)) - m.isotropic(target)) < 1.0e-11
    obj = m.Objective(op, group, p, target, 8, penalty=0.0)
    v = np.log(start[obj.first])
    h = 1.0e-5
    _, jac = obj.at(v)
    for j, u in enumerate(np.eye(len(v))):
        fd = (obj.at(v + u * h)[0] - obj.at(v - u * h)[0]) / (2 * h)
        np.testing.assert_allclose(jac[:, j], fd, rtol=0.0, atol=1e-8)
    got, _ = obj.fit(start)
    np.testing.assert_allclose(got, a, atol=1.0e-6, rtol=0.0)
    assert got[1] == got[2]


def test_uniform_tensor_limitation(models):
    m, _ = models
    xyz = np.random.default_rng(137).normal(size=(10, 3)) * 2.0
    op = m.Operator(xyz)
    sites = np.linspace(0.2, 1.0, 10)
    target = op.solve(sites, False)
    small, full = [m.identifiability(op, np.arange(10), sites, target, d) for d in (3, 8)]
    assert small["rank"] <= 6 and small["nullity"] >= 4
    assert full["rank"] == 10 and full["nullity"] == 0
