"""Rigid volume derivatives, sign, symmetry and diagnostic release limits."""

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


def test_center_strain(module):
    p = module("molecular_virial.pressure")
    x = np.array([[[0, 0, 0], [0.96, 0, 0], [0, -0.96, 0]]], float) + np.array(
        [[[0.3, 0.4, 0.2]], [[2, 3, 4]]]
    )
    shifted = p.displaced(x, 0.0001)
    delta = shifted - x
    np.testing.assert_allclose(delta, np.broadcast_to(delta[:, :1], x.shape), atol=1e-14)
    w = np.array([15.999, 1.008, 1.008])[None, :, None]
    np.testing.assert_allclose((shifted * w).sum(axis=1), 1.0001 * (x * w).sum(axis=1))
    x[0, 2] += 28.0
    with pytest.raises(ValueError):
        p.displaced(x, 0.0001)


def test_sign_factor_and_extrapolation(module):
    p = module("molecular_virial.pressure")
    volume = 1123.0

    def energy(e):
        return 11.25 - 72 * e + 3 * e * e - 1e5 * e**3

    table = {k: energy(k * p.SCALE) for k in p.OFFSETS}
    fd = p.derivatives(table, volume)
    assert fd["extrap"] == pytest.approx(68568.415 * 72 / (3 * volume), abs=1e-7)
    assert fd["wide"] > fd["narrow"] > fd["extrap"]
    with pytest.raises(ValueError):
        p.derivatives({k: v for k, v in table.items() if k != 2}, volume)


def test_direct_failure_is_kept_separate(module):
    d = module("molecular_virial.diagnosis")
    normal = {k: dict(error=0.0, spread=0.0, ok=True) for k in ("S", "M", "D", "D-S", "M-S", "M-D")}
    normal["D"].update(ok=False, error=70.0)
    assert d.energy_approved(normal)
    assert not normal["D"]["ok"]
    normal["D"]["spread"] = 21
    assert not d.energy_approved(normal)
    normal["D"]["spread"] = 0.0
    normal["M"]["error"] = 21.0
    assert not d.energy_approved(normal)
    with pytest.raises(ValueError):
        d.energy_approved({"S": normal["S"]})


def test_derivative_components(module):
    d = module("molecular_virial.diagnosis")
    x = np.arange(54).reshape(6, 3, 3) * 0.2
    u = d.vectors(x)
    assert set(u) == set(d.PROBES)
    np.testing.assert_allclose(
        (u["internal"] * np.array([15.999, 1.008, 1.008])[None, :, None]).sum(axis=1),
        0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(np.linalg.norm(u["translation"], axis=2), 1.0, atol=1e-12)
    np.testing.assert_allclose(d.vectors(x + 7)["internal"], u["internal"], atol=1.0e-12)
    np.testing.assert_array_equal(d.vectors(x + 7)["translation"], u["translation"])
