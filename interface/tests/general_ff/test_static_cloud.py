"""Input limits and compiler contracts for a static charge plus penetration table."""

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
    return lambda suffix: importlib.import_module(suffix)


def test_diatomic_graph_and_single_point(get):
    export = get("static_cloud.export")
    panel = get("static_cloud.panel")
    req = panel.synthetic()["diatomic"]
    elements, smiles, items = export.decode(req)
    assert elements == [1, 8] and len(smiles) == 2
    assert items["left"][1].shape == (1, 2, 3)
    assert export.decode(dict(graphs=smiles))[2] is None
    for invalid in (
        dict(req, steps=1),
        dict(req, steps=False),
        dict(req, polarization=False),
        dict(req, short_range="27A"),
        dict(req, molecules=req["molecules"][:1]),
    ):
        with pytest.raises(ValueError):
            export.decode(invalid)


@pytest.mark.parametrize(
    "s", ["", "O", "[H:1]O[H:2]", "[H:1][H:1]", "[H:1].[H:2]", "[H:1][2H:2]", "[H:1][H:2] title"]
)
def test_mapped_graph(get, s):
    with pytest.raises((ValueError, RuntimeError)):
        get("static_cloud.export").decode(dict(graphs=[s]))


def test_bad_diatomic_geometry(get):
    export = get("static_cloud.export")
    panel = get("static_cloud.panel")
    req = panel.synthetic()["diatomic"]
    for xyz in (
        [],
        [[0, 0, 0], [0, 0, float("nan")]],
        [[0, 0, 0], [0, 0, True]],
        [[0, 0, 0], [0, 0, 5.0]],
    ):
        req["molecules"][0]["xyz"] = xyz
        with pytest.raises(ValueError):
            export.decode(req)


def test_unique_rows_for_repeated_templates(get, tmp_path):
    mod = get("static_cloud.export")
    table = {"A": dict(z=[1, 1], q=[0.0, 0.0], core=[1.0, 1.0], grid=[2.25, 2.25])}
    sha = mod.publish_table(tmp_path, table, ["A", "A"])
    meta = get("nonbonded.identity").read(tmp_path / "sites.json", sha)
    assert meta["index"] == [1, 1]
    assert len((tmp_path / "sites.tsv").read_text().splitlines()) == 3
    np.testing.assert_equal(meta["molecules"][0], table["A"])
