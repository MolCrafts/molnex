"""Invariance of native-axis request policies and original graph moments."""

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


def test_h2o_bisector_graph_axis(module):
    g = module("offline.graph_axes")
    a = module("axes")
    xyz = np.array([[0.0, 0.0, 0.0], [0.75695, 0.58588, 0], [-0.75695, 0.58588, 0]])
    row = dict(
        z=[8, 1, 1],
        recipe=[[a.BISECT, 1, 2, 0], [a.ZX, 0, 2, 1], [a.ZX, 0, 1, 2]],
        coeff=[
            [0.4, 0.1, 0.3, 0.25, 0.02],
            [0.01, 0.03, 0.05, 0.02, 0.01],
            [0.01, 0.03, 0.05, 0.02, 0.01],
        ],
        bonds=[[0, 1], [0, 2]],
    )
    row["frames"] = module("native_rank.frames").project(row, xyz)
    audit = g.graph_table({"water": row}, xyz, "graph")
    assert audit["graph_sites"] == 3 and not audit["projected"]
    assert row["frames"][0]["axis"] == "bisector"
    assert row["frames"][1]["axis"] == "z-then-x"
    assert max(g.axes_native.errors(row, xyz[None])) < 1e-12


def test_linear_axis_limits(module):
    g = module("offline.graph_axes")
    a = module("axes")
    xyz = np.array([[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]])
    row = dict(
        z=[8, 6, 8],
        recipe=[[a.AXIAL, 1, 0, 0], [a.LINE, 0, 2, 1], [a.AXIAL, 1, 2, 2]],
        bonds=[[0, 1], [1, 2]],
        coeff=[[0.0, 0.0, 0.3, 0.0, 0.0]] * 3,
    )
    row["frames"] = module("native_rank.frames").project(row, xyz)
    with pytest.raises(ValueError, match="Site 2"):
        g.graph_table({"linear": row}, xyz, "graph")
    u = g.graph_table({"linear": row}, xyz, "auto")
    assert u["graph_sites"] == 2 and u["projected"] == [
        dict(molecule="linear", atom_id=2, rule=a.LINE)
    ]
    assert "torque" in u["forces"]


def test_reject_bad_axis_map_and_missing_coefficients(module):
    g = module("offline.graph_axes")
    a = module("axes")
    xyz = np.zeros((1, 3))
    row = dict(z=[8], frames=[{}], recipe=[[a.AXIAL, 1, 0, 0]], coeff=[[0.4, 0.1, 0.3, 0.25, 0.02]])
    with pytest.raises(ValueError, match="Invalid graph frame"):
        g.graph_table({"bad": row}, xyz, "auto")
    row["recipe"] = []
    with pytest.raises(ValueError, match="Missing graph multipoles"):
        g.graph_table({"bad": row}, xyz, "graph")


def test_cli_mode_excludes_periodic_requests(module):
    cli = module("offline.cli")
    for target in ("box", "extended-box", "flexible", "charge", "cloud"):
        with pytest.raises(SystemExit):
            cli.parse([target, "input.json", "--axes", "graph", "--out", "out"])
    assert (
        cli.parse(
            ["electrostatics", "input.json", "--out", "out", "--axes", "graph", "--compact"]
        ).axes
        == "graph"
    )
