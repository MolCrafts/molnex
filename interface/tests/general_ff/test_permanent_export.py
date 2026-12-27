"""Topology-only, single-inference tables, typed coordinate binding and public mode checks."""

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


def build(module, rank=2, on=True):
    examples = module("permanent_export.examples")
    core = module("permanent_export.topology")
    infer = module("permanent_export.infer")
    t = core.decode(examples.request(rank, on))
    rows = {}
    for k, v in t.templates.items():
        g = v.graph
        n = len(g["z"])
        import torch

        d = dict(charge=torch.zeros(n, dtype=torch.double))
        if rank:
            d["coefficients"] = torch.full((n, (0, 2, 5)[rank]), 0.031, dtype=torch.double)
        w = np.zeros(513)
        w[0] = -0.1
        rows[k] = infer.record(v, dict(physical=d), torch.zeros(n, 512, dtype=torch.double), w)
    return t, dict(
        origin=core.provenance(t),
        topology=t.record(),
        tables=rows,
        graph_evaluations=len(rows),
        batches=1,
        network_calls_per_step=0,
    )


@pytest.mark.parametrize(
    "cfg",
    [
        {"permanent_rank": 0},
        {"permanent_rank": True},
        {"permanent_rank": 3},
        {"nh2": 1},
        {"short_range": "78A"},
        {"penetration": True},
        {"polarization": 0},
        {"steps": 0},
        {"templates": {"water": "[O:1]([H:2])[H:3]"}},
        {"templates": {"ion": "[O-:1][H:2]"}},
        {"templates": {"bad": "[2H:1][H:2]"}},
        {"templates": {"missing": "[NH2:1][C:2]"}},
    ],
)
def test_invalid_requests(module, cfg):
    obj = module("permanent_export.examples").request(2, True)
    with pytest.raises(ValueError):
        module("permanent_export.topology").decode(dict(obj, **cfg))


def test_alias_graph_once(module):
    ex = module("permanent_export.examples")
    obj = ex.request(2, True)
    obj["templates"].update(duplicate=ex.METHYLAMINE, reverse="[H:2][O:1][H:3]")
    top = module("permanent_export.topology").decode(obj)
    assert len(top.templates) == 2 and len(top.refs) == 4
    assert top.refs["water"] == top.refs["reverse"]
    assert top.refs["amine"] == top.refs["duplicate"]


@pytest.mark.parametrize(
    ("rank", "enabled"), [(0, False), (1, False), (1, True), (2, False), (2, True)]
)
def test_static_roundtrip_and_reuse(module, tmp_path, rank, enabled):
    t, d = build(module, rank, enabled)
    e = module("permanent_export.examples")
    tables = module("permanent_export.tables")
    render = module("permanent_export.render")
    stamp = tables.write(tmp_path, t, d)
    topo, values, token = tables.read(tmp_path)
    assert d == values and token == stamp
    for label, h in [("bent", 0.42), ("plane", 0.0), ("inverted", -0.42)]:
        out = tmp_path / label
        out.mkdir()
        deck = render.render(out, topo, values, e.coordinates(h, True), "graph", token)
        assert deck["parameters"] == stamp
        assert deck["instances"][-1]["input_row_to_lammps_id"] == list(range(17, 10, -1))
        assert deck["network_calls_per_step"] == 0 and not deck["production"]
        assert ("system.prm" in deck["files"]) == bool(rank)
        assert "exclude molecule/intra all" in (out / "system.in").read_text()
        if rank:
            data = (out / "system.prm").read_bytes()
            assert data.count(b"multipole-mnx-nh2 ") == int(enabled) * 2
            assert data == (tmp_path / "bent/system.prm").read_bytes()
        else:
            assert set(deck["files"]) == {"system.data", "system.in"}
    (tmp_path / "parameters.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        tables.read(tmp_path)


@pytest.mark.parametrize(
    "mutation",
    ["wrong_map", "wrong_z", "length", "steps", "overlap", "unknown", "nan", "duplicate"],
)
def test_bad_coordinates(module, mutation):
    t, _ = build(module)
    req = module("permanent_export.examples").coordinates()
    a, b = req["instances"]
    if mutation == "wrong_map":
        a["atoms"][0][0] = 3
    if mutation == "wrong_z":
        a["atoms"][1][1] = 7
    if mutation == "length":
        a["atoms"][1][2] = 2.5
    if mutation == "steps":
        req["steps"] = True
    if mutation == "overlap":
        b["atoms"][0] = [1, 8, 0.0, 0.0, 1.0]
        b["atoms"][1] = [2, 1, 0.957, 0.0, 1.0]
        b["atoms"][2] = [3, 1, -0.24, 0.93, 1.0]
    if mutation == "unknown":
        a["template"] = "missing"
    if mutation == "nan":
        a["atoms"][3][2] = float("nan")
    if mutation == "duplicate":
        a["atoms"][3][0] = 3
    with pytest.raises(ValueError):
        module("permanent_export.coordinates").bind(t, req)


def test_same_element_swap_and_singular_frames(module):
    t, _ = build(module)
    req = module("permanent_export.examples").coordinates()
    atoms = req["instances"][0]["atoms"]
    atoms[2][2:], atoms[4][2:] = atoms[4][2:], atoms[2][2:]
    c = module("permanent_export.coordinates")
    with pytest.raises(ValueError, match="connectivity"):
        c.bind(t, req)
    with pytest.raises(ValueError, match="Singular"):
        c.validate_axes(
            [[4, 1, 2, 3], [0, 1, 1, 1], [0, 2, 2, 2], [0, 3, 3, 3]],
            np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        )


def test_contact_and_long_bond_are_separate_flags(module):
    c = module("permanent_export.coordinates")
    x = [[0.0, 0.0, 0.0], [1.49, 0.0, 0.0], [1.49, 1.45, 0.0]]
    flags = c.inspect([6, 6, 6], [[0, 1], [0, 2]], x)
    assert {f["problem"] for f in flags} == {"long bond", "short nonbonded contact"}
    assert all(3 in f["maps"] for f in flags)
    assert not c.inspect([6, 6, 6], [[0, 1], [1, 2]], x)


@pytest.mark.parametrize("mutation", ["recipe", "coeff", "q", "sites", "keys", "gamma", "extra"])
def test_wrong_table_rejected(module, mutation):
    t, d = build(module)
    a = d["tables"][t.refs["amine"]]
    if mutation == "recipe":
        a["recipe"] = [row[:] for row in a["recipe"]]
        a["recipe"][0][1] = 3
    if mutation == "coeff":
        a["coeff"][0] = [0.1, 0.2]
    if mutation == "q":
        a["q"][2], a["q"][3] = 0.1, -0.1
    if mutation == "sites":
        a["sites"][0][2] = 4
    if mutation == "gamma":
        a["gamma"][0] = 1.0
    if mutation == "keys":
        del a["q"]
    if mutation == "extra":
        a["alpha"] = 0.0
    with pytest.raises(
        ValueError,
    ):
        module("permanent_export.tables").validate(t, d)


def test_ambiguous_json_and_resubmission(module, tmp_path):
    path = tmp_path / "request.json"
    path.write_text('{"name":1,"name":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        module("permanent_export.topology").load(path)
    cli = module("permanent_export.permanent_ff")
    a = cli.parse(
        ["--from-tables", "a", "--engine", "stock", "--geometry", "xyz", "--out", str(tmp_path)]
    )
    with pytest.raises(FileExistsError):
        cli.execute(a)
    with pytest.raises(SystemExit):
        cli.parse(["--from-tables", "a", "--kit", "b", "--out", "c"])


def test_geometry_edits_are_local_to_one_request(module):
    examples = module("permanent_export.examples")
    first = examples.coordinates(repeat=True)
    second = examples.coordinates(repeat=True)
    for item in first["instances"]:
        item["atoms"][0][4] -= 2.25
        item["atoms"].reverse()
    assert second == examples.coordinates(repeat=True)
    assert second["instances"][1]["atoms"][0] == [1, 8, 0.0, 0.0, 3.25]
    assert examples.W == second["instances"][1]["atoms"]
