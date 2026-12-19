"""Symmetry, stable response and lower bound checks using analytically known operators."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def model(monkeypatch):
    folder = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module("site_fields.bounds")


def test_irreducible_components(model):
    g = model.mirrors()
    assert g.shape == (4, 9, 9)
    b = model.sym_basis(g)
    assert b.shape == (16, 9, 9)
    for u in g:
        np.testing.assert_allclose(u @ u, np.eye(9), atol=1e-13)
        np.testing.assert_allclose(u @ b @ u.T, b, atol=1e-13)
    np.testing.assert_allclose(b, b.transpose(0, 2, 1), atol=1e-13)
    np.testing.assert_allclose(b.reshape(-1, 81) @ b.reshape(-1, 81).T, np.eye(16), atol=1e-13)
    assert model.sym_basis(g[:1]).shape == (45, 9, 9)


def test_exact_recovery(model):
    rng = np.random.default_rng(137)
    raw = rng.standard_normal((9, 9))
    wanted = model.average(raw @ raw.T + np.eye(9), model.mirrors())
    fields = [rng.standard_normal((9, 8)) * scale for scale in (1, 1e-3, 1e3)]
    targets = [x.T @ wanted @ x for x in fields]
    # Match the explicit symmetrization of the stored double-precision QM labels.
    targets = [(k + k.T) * 0.5 for k in targets]
    task = model.Design(fields, targets)
    out = task.unrestricted()
    assert out["rank"] == 16 and out["rms"] < 1e-12
    np.testing.assert_allclose(out["operator"], wanted, atol=1e-11)
    stable = task.constrained()
    assert stable["rms"] < 1e-8
    assert stable["certificate"]["lower"] < 1e-8
    np.testing.assert_allclose(stable["operator"], wanted, atol=2e-6, rtol=1e-7)


def test_active_psd_cone_and_dual_certificate(model):
    fields = [np.eye(9)]
    reference = np.diag(np.array([-1.0, 2.0, 3.0] * 3))
    task = model.Design(fields, [reference])
    assert task.unrestricted()["rms"] < 1e-12
    out = task.constrained()
    v = out["certificate"]
    np.testing.assert_allclose(out["operator"], np.maximum(reference, 0), atol=1e-11)
    assert abs(out["rms"] - 1 / np.sqrt(14)) < 1e-12
    dual = np.array(v["dual"])
    assert np.linalg.eigvalsh(task.adjoint(dual)).min() >= -1e-12
    assert abs(dual @ dual + 2 * dual @ task.y + out["rms"] ** 2) < 1e-10
    assert v["gap"] < 1e-9


def test_mirror_constraint_is_real(model):
    ref = np.diag(np.arange(1.0, 10.0))
    x = [np.eye(9)]
    generic = model.Design(x, [ref], False).unrestricted()
    tied = model.Design(x, [ref], True).constrained()
    assert generic["rms"] < 1e-12 < tied["rms"]
    np.testing.assert_allclose(tied["operator"], model.average(ref, model.mirrors()), atol=1e-10)
    part = tied["blocks"][0]
    assert part["off_diagonal"] is None
    assert abs(part["diagonal_sq"] + part["cross_sq"] - tied["rms"] ** 2) < 1e-12


def test_missing_span_and_bad_sources(model):
    with pytest.raises(ValueError, match="span"):
        model.Design([np.zeros((9, 9))], [np.eye(9)])
    with pytest.raises(ValueError, match="Invalid input"):
        model.Design([np.ones((8, 9))], [np.eye(9)])
    with pytest.raises(ValueError, match="Invalid input"):
        model.Design([np.eye(9)], [np.zeros((9, 9))])
