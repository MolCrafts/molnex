"""Input validation and rigid-frame algebra for the multipole exporter."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def get(monkeypatch):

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
    ):
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(src))
    return lambda suffix: importlib.import_module("native_rank." + suffix)


def test_molpy_rigid_requests_keep_atom_order_and_reject_reflections(get, monkeypatch):
    fixtures = get("fixtures")
    neutral = fixtures.cases()["neutral"]
    moved = next(row for tag, row in fixtures.requests() if tag.startswith("turned-"))
    for before, after in zip(neutral, moved["molecules"], strict=True):
        assert before["smiles"] == after["smiles"]
        expected = np.array(before["xyz"]) @ fixtures.TURN + fixtures.SHIFT
        np.testing.assert_allclose(after["xyz"], expected, atol=2e-15, rtol=0)
    monkeypatch.setattr(fixtures, "TURN", np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError):
        list(fixtures.requests())
    with pytest.raises(ValueError):
        fixtures.molecule("[Na+:1]", [[0, 0, 0]], [np.inf, 0, 1])


def test_input_coverage_and_integrators(get):
    selection = get("selection")
    export = get("export")
    records = list(get("fixtures").requests())
    branches = set()
    for name, req in records:
        cfg, items, elements = selection.decode(req)
        branches.add(tuple(cfg.items()))
        assert len(items) == len(req["molecules"]) and elements == sorted(set(elements))
        script = export.program(
            req, ["pair_coeff 1 2 table system.table T"] if req["penetration"] else []
        )
        assert ("amoeba" in script) == bool(req["permanent_rank"] or req["polarization"])
        assert ("polar/rspace" in script) == req["polarization"]
        assert ("table spline" in script) == req["penetration"]
        assert "python" not in script
        if req["steps"]:
            assert req["short_range"] == "27A" and "rigid/nve molecule" in script
        else:
            assert "run 0\nunfix evaluate" in script and "rigid/nve" not in script
        if name == "neutral-r0-S":
            assert "coul/cut 14.0" in script and "table" not in script
    assert len(branches) == 18 and len(records) == 64


@pytest.mark.parametrize(
    "bad",
    [
        {"permanent_rank": True},
        {"permanent_rank": -1},
        {"permanent_rank": 3},
        {"permanent_rank": 1.0},
        {"polarization": 1},
        {"penetration": 0},
        {"short_range": "27A"},
        {"short_range": "other"},
        {"steps": 1},
        {"steps": False},
        {"profile": "gas13"},
        {"profile": None},
        {"box": 35},
        {"profile": "gas14", "short_range": "27A", "steps": 1, "penetration": True},
    ],
)
def test_reject_bad_settings(get, bad):
    req = dict(get("fixtures").requests())["ionic-r0-S"]
    with pytest.raises(ValueError):
        get("selection").decode(dict(req, **bad))


def test_gas_range(get):
    selection = get("selection")
    req = dict(get("fixtures").requests())["water-r2-P-cp-27"]
    w = req["molecules"][0]

    def shifted(x):
        return dict(req, molecules=[w, dict(w, xyz=(np.array(w["xyz"]) + [x, 0, 0]).tolist())])

    for dx in (0.1, 12.3, 13.5, 14):
        with pytest.raises(ValueError):
            selection.decode(shifted(dx))
    for dx in (0.1, 13.5, 14):
        with pytest.raises(ValueError):
            selection.decode(dict(shifted(dx), profile="gas14"))
    cfg, items, elements = selection.decode(dict(shifted(12.3), profile="gas14"))
    assert cfg["permanent_rank"] == 2 and elements == [1, 8] and len(items) == 2


def test_stable_bonded_frame(get):
    m = get("frames")
    x = np.array([[0.0, 0, 0], [0, 0, 1], [1, -2, 0]])
    adj = [{1}, {0, 2}, {1}]
    moment = np.array([1.0, -0.3, -2.0])
    theta = np.array([[0.3, 0.1, 0.2], [0.1, 0.4, -0.1], [0.2, -0.1, -0.7]])
    frame = m.choose(x, adj, 0, moment, theta)
    assert frame["atoms"] == [1, 2]
    z = x[1]
    y = np.cross(z, x[2])
    y /= np.linalg.norm(y)
    rotation = np.stack([np.cross(y, z), y, z])
    np.testing.assert_allclose(rotation.T @ np.asarray(frame["mu"]), moment, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        rotation.T @ np.asarray(frame["theta"]) @ rotation, theta, rtol=0, atol=1e-12
    )
    assert m.choose(x, adj, 0, moment * 0, theta * 0)["atoms"] == []
    x[2] = [0, 0, 2.0]
    assert m.choose(x, adj, 0, np.array([0.0, 0.0, 1.0]), np.diag([-0.2, -0.2, 0.4]))["atoms"] == [
        1
    ]
    with pytest.raises(ValueError, match="nonaxial"):
        m.choose(x, adj, 0, moment, theta)


def test_reject_long_graph(get):
    sample = dict(get("fixtures").requests())["ionic-r0-S"]
    x = [[0, 0, 0], [1.2, 0, 0], [2.4, 0, 0], [3.6, 0, 0], [4.8, 0, 0]]
    a = {"smiles": "[H:1][O:2][O:3][O:4][H:5]", "xyz": x}
    b = dict(sample["molecules"][0])
    b["xyz"] = (np.array(b["xyz"]) + [0, 2.0, 0]).tolist()
    with pytest.raises(ValueError, match="diameter"):
        get("selection").decode(dict(sample, molecules=[a, b]))
