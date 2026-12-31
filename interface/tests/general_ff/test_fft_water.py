"""Checks with no dependence on cluster credentials or external molecule records."""

from __future__ import annotations

import importlib
from pathlib import Path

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


def test_cross_build_is_required(module, monkeypatch, tmp_path):
    c = module("fft_water.contract")
    h = "c" * 64
    monkeypatch.setattr(c, "plan", lambda root: None)
    record = dict(
        plan=c.PLAN,
        source=c.digest(c.__file__),
        builder=c.BUILD,
        fftw=dict(library="FFTW3", native=["b", "c", "mpi", "lmp"]),
        previous=dict(library="KISS", native=["a", "c", "mpi", "lmp"]),
    )
    monkeypatch.setattr(c, "read", lambda path, token: record)
    assert c.build(tmp_path, h) is record
    for name in ("FFTW", "KISS", None):
        record["fftw"]["library"] = name
        with pytest.raises(ValueError):
            c.build(tmp_path, h)
    record["fftw"]["library"] = "FFTW3"
    record["previous"]["native"][-1] = "different"
    with pytest.raises(ValueError):
        c.build(tmp_path, h)
    with pytest.raises(ValueError):
        c.build(tmp_path, "")


def test_mismatched_native_branch_or_permit(module, tmp_path, monkeypatch):
    c = module("fft_water.contract")
    h = "c" * 64
    p = "d" * 64
    native = ["binary", "mpi", "version", "suffix"]
    monkeypatch.setattr(c, "build", lambda root, token: dict(fftw=dict(native=native), program=h))
    receipt = dict(
        engine=h,
        mode="S",
        plan=c.PLAN,
        validator=c.digest(Path(c.__file__).with_name("compare.py")),
        approved=True,
        original=c.OLD_PERMITS["S"],
        permit=p,
    )
    control = dict(
        approved=True,
        parallel=dict(passed=True),
        mode="S",
        ranks=8,
        grid=36,
        source=c.series.BASE,
        plan=c.PARENT,
        native=native,
        driver=h,
        program=c.digest(c.preflight.__file__),
        audit=c.digest(c.audit.__file__),
        variants=c.digest(c.series.__file__),
        short={"a": {"passed": True}, "b": {"passed": True}},
    )
    monkeypatch.setattr(
        c, "read", lambda path, token: receipt if "ready-" in path.name else control
    )
    assert c.approved(tmp_path, h, "S", p) == control
    with pytest.raises(ValueError):
        c.approved(tmp_path, h, "P", p)
    for key, val in (
        ("mode", "P"),
        ("approved", False),
        ("driver", "bad"),
        ("native", []),
        ("ranks", 3),
        ("short", {"a": {"passed": True}}),
        ("grid", 0),
        ("parallel", {"passed": False}),
    ):
        keep = control[key]
        control[key] = val
        with pytest.raises(ValueError):
            c.approved(tmp_path, h, "S", p)
        control[key] = keep
    receipt["original"] = c.OLD_PERMITS["P"]
    with pytest.raises(ValueError):
        c.approved(tmp_path, h, "S", p)
