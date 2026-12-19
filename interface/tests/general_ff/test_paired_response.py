"""Rigid frame, differential error identities and charge-stratified bootstrap."""

from __future__ import annotations

import importlib
import json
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


@pytest.mark.parametrize("historical", [True, False])
def test_signed_table_checks_producer_and_panel_even_on_a_registered_file(
    module, monkeypatch, tmp_path, historical
):
    m = module("paired_response.measure")
    p = m.pairs
    spec = tmp_path / "evidence/spec.md"
    spec.parent.mkdir()
    spec.write_text("paired")
    monkeypatch.setattr(p, "SPEC", m.c.digest(spec))
    path = tmp_path / "records/terms.json"
    path.parent.mkdir()
    token = "SOURCE" if historical else "MOLPY_SOURCE"
    data = dict(
        program=m.PROGRAM_123 if historical else m.c.digest(p.__file__),
        spec=p.SPEC,
        panels=p.quantum.PANELS,
        pins=m.PINS_123 if historical else p.PROOFS,
        rows=[{}] * 288,
        methods=list(p.METHODS),
    )
    path.write_text(json.dumps(data))
    monkeypatch.setattr(m, token, m.c.digest(path))
    assert m.signed_terms(tmp_path) == (m.c.digest(path), data["rows"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Unregistered"):
        m.signed_terms(tmp_path)
    for field in ("program", "pins", "panels"):
        path.write_text(json.dumps({**data, field: "wrong"}))
        monkeypatch.setattr(m, token, m.c.digest(path))
        with pytest.raises(ValueError, match="Stale"):
            m.signed_terms(tmp_path)


def test_surface_forecast_cannot_switch_cohorts_or_change_arrays(module, monkeypatch, tmp_path):
    a = module("surface_profiles.assess")
    spec = tmp_path / "evidence/spec.md"
    spec.parent.mkdir()
    spec.write_text("forecast")
    monkeypatch.setattr(a.src, "SPEC", a.digest(spec))
    path = tmp_path / "records/new.npz"
    path.parent.mkdir()
    np.savez(path, test=np.ones(2))
    receipt = path.with_suffix(".json")
    info = dict(
        program=a.digest(a.src.__file__),
        operators=a.digest(a.src.bridge.__file__),
        profiles=a.digest(a.p.__file__),
        spec=a.src.SPEC,
        source=a.supplement.PARENT,
        methods=list(a.p.METHODS),
        arrays=a.digest(path),
        side="new",
    )
    receipt.write_text(json.dumps(info))
    monkeypatch.setattr(a, "MOLPY_NEW", a.digest(receipt))
    assert a.signed_forecast(tmp_path, "new") == (a.MOLPY_NEW, info, path)
    (receipt.parent / "historical.json").write_bytes(receipt.read_bytes())
    with pytest.raises(ValueError, match="Unregistered"):
        a.signed_forecast(tmp_path, "historical")
    for field in ("operators", "source", "profiles", "side"):
        receipt.write_text(json.dumps({**info, field: "wrong"}))
        monkeypatch.setattr(a, "MOLPY_NEW", a.digest(receipt))
        with pytest.raises(ValueError, match="Different predictions"):
            a.signed_forecast(tmp_path, "new")
    receipt.write_text(json.dumps(info))
    monkeypatch.setattr(a, "MOLPY_NEW", a.digest(receipt))
    np.savez(path, test=np.zeros(2))
    with pytest.raises(ValueError, match="Different predictions"):
        a.signed_forecast(tmp_path, "new")


def test_proper_rotation_removes_only_the_rigid_motion(module):
    p = module("paired_response.pairs")
    rng = np.random.default_rng(29)
    x = rng.normal(size=(19, 3))
    r = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    r[:, -1] *= np.linalg.det(r)
    z = np.arange(19) < 12
    y = x @ r + [1.4, -2.0, 0.6]
    y[~z, 2] += 10
    op, gap = p.rotation(x, y, z)
    assert gap < 1e-12
    np.testing.assert_allclose(op, r.T, rtol=0, atol=1e-12)
    errors = rng.normal(size=(6, 3))
    terms = p.terms(errors, errors @ r, op)
    np.testing.assert_allclose(terms[:, 3:], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(terms[:, 2], np.linalg.norm(errors, axis=1), rtol=0, atol=1e-12)
    mirror, yerr = p.rotation(x, -x, z)
    assert yerr > 0.1 and np.linalg.det(mirror) > 0.999999


def test_alignment_needs_two_axes(module):
    p = module("paired_response.pairs")
    x = np.eye(3) * 0.0
    x[:, 0] = np.arange(3)
    with pytest.raises(ValueError, match="not identifiable"):
        p.rotation(x, x, np.ones(3, dtype=bool))


def test_common_and_opposite_vectors_have_equal_per_frame_error(module):
    p = module("paired_response.pairs")
    x = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    y = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    result = p.terms(x, y, np.eye(3))
    np.testing.assert_allclose(result, [[1, 1, 1, 0, 0], [1, 1, 0, 2, 0], [2, 5, 3.5, 3, 3]])


def test_stratified_resampling_and_energy_share(module):
    m = module("paired_response.measure")
    net = np.array([1, 1, 0, -1, 0, 0])
    idx = m.indices(net)
    np.testing.assert_array_equal(idx, m.indices(net))
    assert idx.shape == (4096, 6)
    for v, n in [(-1, 1), (1, 2), (0, 3)]:
        assert np.all((net[idx] == v).sum(axis=1) == n)
    terms = np.tile([1, 1, 0, 2, 0], (6, 1))
    terms[:3] = [1, 1, 1, 0, 0]
    out = m.metrics(terms, idx)
    assert out["fraction"] == 0.5
    # Pool sums before taking the ratio, including unequal molecule magnitudes.
    terms[3:] *= 2
    assert m.metrics(terms, idx)["fraction"] == pytest.approx(4 / 5)


def test_increment_accounting_and_frame_covariance(module):
    p = module("paired_response.pairs")
    rng = np.random.default_rng(101)
    entries = []
    for _ in range(2):
        x = rng.normal(size=(12, 3))
        mu = rng.normal(size=(6, 3))
        y = rng.normal(size=3)
        entries.append(
            dict(
                x=x,
                pred=mu,
                target=y,
                err=mu - y,
                flags=False,
                mask=np.ones((12, 5)),
                gap=0.0,
                net=1,
            )
        )
    z = np.array([6] * 8 + [1] * 4)
    one = p.record(*entries, z, False)
    for r in entries:
        op = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        for k in ["x", "pred", "target", "err"]:
            r[k] = r[k] @ op
        r["x"] += rng.normal(size=(1, 3))
    two = p.record(*entries, z, False)
    for label in ("heavy", "all"):
        for k in ("values", "increment", "prediction_D", "reference_D"):
            np.testing.assert_allclose(one[label][k], two[label][k], rtol=0, atol=1e-11)
