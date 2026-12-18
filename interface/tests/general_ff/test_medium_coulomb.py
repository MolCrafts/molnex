"""Frozen electrostatic ledger checks, independent of the optional PySCF environment."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def ledger(monkeypatch):
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(src))
    return importlib.import_module("medium_coulomb.ledger")


def test_partition_access(ledger):
    stamp = "c" * 64
    for split in ("fit", "dev"):
        ledger.check_request(split, None)
        with pytest.raises(ValueError):
            ledger.check_request(split, stamp)
    ledger.check_request("confirm", stamp)
    for val in (None, "", stamp[1:], [stamp]):
        with pytest.raises(ValueError):
            ledger.check_request("confirm", val)
    with pytest.raises(ValueError):
        ledger.check_request("test", None)


def frame(ledger):
    pose = dict(a="i", b="j", shift=[0.0, 2.0, 0.0], nearest=2.3)
    terms = [100.0, -106.0, -110.0, 115.99]
    return pose, dict(
        pose,
        pose=2,
        terms=terms,
        coulomb=sum(terms) * ledger.KCAL,
        residual=1.0e-13,
        reciprocity=1.0e-11,
    )


def test_atomic_terms(ledger):
    p, x = frame(ledger)
    assert ledger.checked_frame(2, p, x) == x["coulomb"]
    for col, bad in (
        ("a", "k"),
        ("b", "a"),
        ("pose", 1),
        ("shift", [0.0, 0.0, 0.0]),
        ("nearest", 2.1),
        ("coulomb", 0.0),
        ("reciprocity", 1e-6),
        ("residual", 1.0e-8),
        ("coulomb", float("nan")),
        ("terms", [-1.0, 1.0, 2.0, -2.01]),
    ):
        with pytest.raises(ValueError):
            ledger.checked_frame(2, p, dict(x, **{col: bad}))


def test_modified_projection_signature(ledger, tmp_path):
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/approval.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        ledger.verification(tmp_path, "d" * 64, "dev", None)
