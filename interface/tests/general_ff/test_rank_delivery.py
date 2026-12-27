"""Check the boundary between a graph-dependent fit and static MD parameters."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):

    pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for key in (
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
        monkeypatch.syspath_prepend(str(root / key))
    return importlib.import_module


@pytest.fixture
def trial(api, monkeypatch, tmp_path):
    """Use a synthetic manifest so tests do not require trained weight files."""
    w = api("native_release.weights")
    selection = api("native_rank.selection")
    header = dict(
        schema="molnex.static-readout.v1",
        task="60A",
        protocol=w.PROTOCOLS["60A"],
        projection=w.PROJECTION,
        freeze="2" * 64,
        origin=dict(
            base=w.B8M,
            channels=w.digest(Path(w.channels.__file__)),
            initial=w.SEALED["27A"],
            permanent_rank=2,
        ),
        choice=dict(static="unit_static", mutual="quarter_mutual"),
        tables={
            "unit_static": dict(shape=[1024, 4], step=32, sha256="3" * 64),
            "quarter_mutual": dict(shape=[1024, 4], step=64, sha256="4" * 64),
        },
    )
    stamp = api("nonbonded.identity").save(tmp_path / "60A/manifest.json", header)
    monkeypatch.setitem(selection.READOUTS, "60A", stamp)
    monkeypatch.setitem(w.SEALED, "60A", stamp)
    return header


@pytest.mark.parametrize("polarized", [False, True])
def test_separate_readouts(api, tmp_path, trial, polarized):
    w = api("native_release.weights")
    name = "mutual" if polarized else "static"
    other = "static" if polarized else "mutual"
    info = w.matched(tmp_path, "60A", name, 2)
    expected = trial["choice"][name]
    assert info["arm"] == expected
    assert info["width"] == 1024
    assert set(info["files"]) == {"60A/manifest.json", "60A/projection.npz", f"60A/{expected}.npy"}
    cfg = api("cluster_transfer.data").setting("p60r2" if polarized else "s60r2")
    assert cfg["polarization"] == polarized
    sel = api("native_rank.selection")
    assert sel.flags(dict(cfg, molecules=[], steps=128)) == cfg
    box = api("offline.cli")
    req = dict(cfg, templates=[], box_A=[], steps=128, save_every=8)
    assert box.box_request(req) == ("amoeba-pme", req)
    for patch in (dict(permanent_rank=0), dict(permanent_rank=1), dict(penetration=False)):
        with pytest.raises(ValueError):
            sel.flags(dict(cfg, molecules=[], steps=0, **patch))
        with pytest.raises(ValueError):
            box.box_request(dict(req, **patch))
    for rank in (0, 1, True):
        with pytest.raises(ValueError):
            w.matched(tmp_path, "60A", name, rank)
    changed = dict(trial, choice=dict(trial["choice"], **{name: trial["choice"][other]}))
    with pytest.raises(ValueError, match="arm"):
        w.identify(changed, "60A", name)


def test_mismatched_source(api, trial, tmp_path):
    w = api("native_release.weights")
    for patch in (
        dict(task="30A"),
        dict(protocol=w.PROTOCOLS["30A"]),
        dict(origin=dict(trial["origin"], permanent_rank=0)),
        dict(origin=dict(trial["origin"], initial=w.SEALED["30A"])),
        dict(projection="5" * 64),
    ):
        with pytest.raises(ValueError):
            w.identify(dict(trial, **patch), "60A", "static")
    trial["tables"]["unit_static"]["shape"][0] = 512
    with pytest.raises(ValueError, match="layout"):
        w.identify(trial, "60A", "static")
    api("nonbonded.identity").save(tmp_path / "60A/manifest.json", trial)
    with pytest.raises(ValueError, match="Hash mismatch"):
        w.matched(tmp_path, "60A", "mutual", 2)


def test_readout_never_used_as_generic_rank_zero(api, trial, tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        api("native_release.weights").plan(tmp_path, "60A", "static", [1, 8])
    data = api("cluster_transfer.data")
    for branch in ("s60r0", "s60r1", "p60r0", "p60r1"):
        with pytest.raises(ValueError):
            data.setting(branch)
    assert len(data.BRANCHES) == 12 and "s60r2" not in data.BRANCHES


def test_far_single_point_does_not_extend_md(api):
    sel = api("native_rank.selection")
    finite = api("native_release.finite")
    req = dict(
        api("cluster_transfer.data").setting("p30r2"), profile="gas16", steps=0, molecules=[]
    )
    assert sel.profile(req) == {"profile": "gas16"}
    assert finite.gas_window(req) == (16.0, 19.0)
    assert finite.distance_limit({}) == finite.CUT
    x = np.asarray([[0.0, 0.0, 0.0], [10.0, 11.0, 0.0]])
    finite.check_distances(x, finite.distance_limit(req))
    with pytest.raises(ValueError):
        finite.check_distances(x, finite.distance_limit(dict(req, profile="gas14")))
    with pytest.raises(ValueError):
        finite.check_distances(np.asarray([[0.0, 0.0, 0.0], [16.0, 0.0, 0.0]]), 16.0)
    for patch in (dict(steps=1), dict(steps=False), dict(profile="gas17"), dict(profile=[])):
        with pytest.raises(ValueError):
            sel.flags(dict(req, **patch))
