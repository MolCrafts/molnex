"""Rigid volume derivatives, sign, symmetry and diagnostic release limits."""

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


def request(p=True):
    water = "[O:1]([H:2])[H:3]"
    return dict(
        short_range="78A",
        permanent_rank=2,
        penetration=True,
        polarization=p,
        profile="gas16",
        steps=0,
        molecules=[
            dict(smiles=water, xyz=[[x, 0, 0], [x + 0.96, 0, 0], [x - 0.24, 0.924, 0]])
            for x in (0.0, 4.0)
        ],
    )


@pytest.mark.parametrize("polar", [True, False])
def test_valid_combination(module, polar):
    m = module("offline.matched")
    items, elements = m.decode(request(polar))
    assert elements == [1, 8] and len(items) == 2
    assert m.settings(polar)["polarization"] is polar
    assert m.MODES["mutual" if polar else "static"] == (6656 if polar else 7168)


@pytest.mark.parametrize(
    "change",
    [
        dict(steps=False),
        dict(steps=1),
        dict(steps=0.0),
        dict(permanent_rank=1),
        dict(permanent_rank=2.0),
        dict(penetration=1),
        dict(penetration=False),
        dict(profile="liquid"),
        dict(short_range="65A"),
        dict(arm="r2_k_joint"),
        dict(polarization=0),
        dict(short_arm="half_static"),
        dict(parent="65A"),
    ],
)
def test_inconsistent_request_is_atomic(module, change, tmp_path):
    m = module("offline.matched")
    out = tmp_path / "never"
    with pytest.raises(ValueError):
        m.execute(tmp_path, dict(request(), **change), out)
    assert not out.exists()


def test_intact_coupled_parent(module, tmp_path, monkeypatch):
    m = module("offline.matched")
    parent = dict(approved=True, arm="r2_k_joint", branch="r2_joint", step=2048, weights=m.PARENT)
    meta = dict(step=7168, shape=[1024, 4], sha256="a" * 64)
    header = dict(
        task="78A",
        protocol=m.PROTOCOL,
        projection=m.selection.PROJECTION,
        origin=dict(static=parent, permanent_rank=2),
        choice=dict(static="half_static"),
        tables=dict(half_static=meta),
    )

    def manifest(path, stamp):
        assert path == tmp_path / "manifest.json" and stamp == m.SIGNED
        return header

    monkeypatch.setattr(m, "read", manifest)
    assert m.chosen(tmp_path, "static") == {
        "78A/manifest.json": m.SIGNED,
        "78A/half_static.npy": meta["sha256"],
    }
    for target, key, bad in [
        (header, "task", "65A"),
        (header, "protocol", "old"),
        (parent, "weights", "a" * 64),
        (parent, "step", 6656),
        (parent, "approved", False),
        (parent, "arm", "r1_k_joint"),
        (meta, "step", 6656),
        (meta, "shape", [4, 1024]),
    ]:
        value = target[key]
        target[key] = bad
        with pytest.raises(ValueError, match="Unmatched"):
            m.chosen(tmp_path, "static")
        target[key] = value
