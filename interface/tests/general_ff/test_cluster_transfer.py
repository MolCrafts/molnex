"""Guard 30A branch selection, rigid dinitrogen handling and result provenance."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture()
def api(monkeypatch):

    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for k in (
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
        monkeypatch.syspath_prepend(str(src / k))
    return importlib.import_module


def nitrogen(smiles="[N:1]#[N:2]"):
    return dict(smiles=smiles, xyz=[[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])


def ensemble(api):
    return dict(
        **api("cluster_transfer.data").setting("p30r2"),
        steps=0,
        profile="gas14",
        molecules=[nitrogen(), api("rank_cluster.panel").sample()[1]],
    )


def test_settings(api):
    data = api("cluster_transfer.data")
    sel = api("native_rank.selection")
    assert len(set(data.BRANCHES)) == 12
    # The original 12 transfer arms stay fixed. Two newer releases are
    # additional matched rank-two branches, each with its own signed weights.
    sealed = api("native_release.pins").SEALED
    assert sel.READOUTS == {v: sealed[v] for v in ("27A", "30A", "60A", "65A")}
    assert len(set(sel.READOUTS.values())) == 4
    for family in ("60", "65"):
        for letter in ("s", "p"):
            name = f"{letter}{family}r2"
            assert name not in data.BRANCHES
            cfg = data.setting(name)
            assert cfg == dict(
                short_range=family + "A",
                permanent_rank=2,
                penetration=True,
                polarization=letter == "p",
            )
            req = dict(cfg, steps=0, molecules=[], profile="gas16")
            assert sel.flags(req) == cfg
            for rank in (0, 1):
                with pytest.raises(ValueError, match="permanent_rank=2"):
                    sel.flags(dict(req, permanent_rank=rank))
            with pytest.raises(ValueError):
                sel.flags(dict(req, penetration=False))
    for name in data.BRANCHES:
        cfg = data.setting(name)
        assert sel.flags(dict(cfg, steps=128, molecules=[])) == cfg
        assert cfg["short_range"] == name[1:3] + "A"
        assert cfg["polarization"] == (name[0] == "p")
        assert cfg["permanent_rank"] == int(name[-1])
    for bad in ["p31r2", "s27r3", "p55r0", "p30r2x"]:
        with pytest.raises(ValueError):
            data.setting(bad)


@pytest.mark.parametrize(
    "patch",
    [
        {"short_range": "30"},
        {"penetration": False},
        {"short_range": []},
        {"short_range": "55A"},
        {"permanent_rank": False},
        {"polarization": 0},
    ],
)
def test_reject_mismatch(api, patch):
    with pytest.raises(ValueError):
        api("rank_cluster.export").decode(dict(ensemble(api), **patch))


def test_linear_single_point(api):
    req = ensemble(api)
    cfg, items, elements = api("rank_cluster.export").decode(req)
    assert elements == [1, 7, 8] and cfg["short_range"] == "30A" and len(items) == 2
    req.pop("profile")
    req["steps"] = 1
    with pytest.raises(ValueError):
        api("rank_cluster.export").decode(req)
    with pytest.raises(ValueError):
        api("native_tables.schema").check_molecule(
            nitrogen()["smiles"], [nitrogen()["xyz"]], single_point=True
        )


@pytest.mark.parametrize("smiles", ["[H:1][H:2]", "[C-:1]#[O+:2]", "[15N:1]#[N:2]", "[N:1]=[N:2]"])
def test_other_diatomics_rejected(api, smiles):
    req = ensemble(api)
    req["molecules"][0] = nitrogen(smiles)
    with pytest.raises(ValueError):
        api("rank_cluster.export").decode(req)


def test_legacy_row_guard(api):
    common = api("nonbonded.pair_export").common_row
    t = dict(
        smiles=nitrogen()["smiles"], z=[7, 7], net=0, q=[0.0, 0.0], core=[5.0, 5.0], grid=[3.0, 3.0]
    )
    assert common(t, False, dinitrogen=True)["q"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        common(t, False)
    with pytest.raises(ValueError):
        common(dict(t, smiles="[N:1]=[N:2]"), False, dinitrogen=True)


@pytest.mark.parametrize(
    "a,b",
    [
        (
            [
                0.4183967773974358,
                1.0,
                5.550000000000001,
                6.8669937990832555,
                4.222250786779579,
                5.2301339579052435,
                0.748378879447774,
            ],
            [
                -0.4003003164315384,
                6.377848832321585,
                4.800000000000001,
                68.4813227443376,
                4.431077509049705,
                20.47494404207473,
                1.0744802368892121,
            ],
        ),
        (
            [
                0.05991619489804407,
                1.0,
                4.7,
                14.690685200130554,
                4.212544862227841,
                5.419396424692377,
                0.8195202056697456,
            ],
            [
                -0.8045799297851957,
                5.368974389510521,
                4.075,
                61.14443891725286,
                4.12788823626654,
                34.90669764452153,
                1.1194448173316855,
            ],
        ),
    ],
)
def test_nonuniform_analytic_knots(api, a, b):
    radial = api("nonbonded.pair_export")
    raw = np.linspace(radial.INNER, 17, 3440)
    e, f = radial.pair_value(raw, a, b, radial.REAL, taper=14, cut=17)
    assert len(radial._inconsistent(raw, e, f)) > 0
    x, e, f = radial._refine_extrema(3440, a, b, radial.REAL, 14, 17)
    assert x[0] == radial.INNER and x[-1] == 17 and e[-1] == f[-1] == 0
    assert np.diff(x).min() > 0 and np.diff(x).max() <= np.diff(raw).max() + 1e-13
    original = radial.pair_value(x, a, b, radial.REAL, taper=14, cut=17)
    np.testing.assert_array_equal([e, f], original)
    force = -np.diff(e) / np.diff(x)
    assert np.all(f[1:-1] >= np.minimum(force[:-1], force[1:]))
    assert np.all(f[1:-1] <= np.maximum(force[:-1], force[1:]))


def test_linear_axis_bounded_projection(api):
    frames = api("native_rank.frames")
    coords = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2e-7, 0.0]])
    z = coords[0] - coords[2] / np.linalg.norm(coords[2])
    z /= np.linalg.norm(z)
    t = 0.1 * (1.5 * np.outer(z, z) - 0.5 * np.eye(3))
    local = ([{1}, {0, 2}, {1}], 1, np.zeros(3), t)
    with pytest.raises(ValueError):
        frames.choose(coords, *local)
    info = frames.choose(coords, *local, linear=True)
    assert info["atoms"] == [0]
    assert 0 < info["projection"]["quadrupole_error"] < 1e-7
    for bad in [t * 10, t + np.diag([0.0, 1e-9, -1e-9])]:
        with pytest.raises(ValueError):
            frames.choose(coords, *local[:3], bad, linear=True)
    with pytest.raises(ValueError):
        frames.choose(coords, local[0], 1, z * 0.001, t, linear=True)
    coords[2, 1] = 1e-5
    with pytest.raises(ValueError):
        frames.choose(coords, *local, linear=True)
