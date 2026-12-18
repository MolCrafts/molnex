"""Support diagnostics do not run a model or use an MD engine."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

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
        "medium",
    ):
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(src))
    return lambda suffix: importlib.import_module("contact_coverage." + suffix)


def test_overlap_and_boundary(get):
    ds = get("distances")
    assert ds.key(35, 15) == ds.key(15, 35)
    assert ds.key(ds.code(35, 11, "both"), ds.code(15, 12, "both")) != ds.key(
        ds.code(35, 12, "both"), ds.code(15, 11, "both")
    )
    assert ds.support(None, 3)["region"] == "absent"
    group = dict(contacts=12, frames=7, sorted_minima=[2.0, 3.0, 3.0, 4.0])
    assert ds.support(group, 2.0 - 2 * ds.TOL)["region"] == "shorter"
    for d, n in ((2.0 - 0.5 * ds.TOL, 1), (3.0, 3), (4.0, 4)):
        item = ds.support(group, d)
        assert item["reach"] == n and item["region"] == (
            "one_to_three" if n < 4 else "four_or_more"
        )
    for bad in (float("nan"), 0.0, -2.0, float("inf")):
        with pytest.raises(ValueError):
            ds.support(group, bad)


def test_minima_and_near_match_distinct_pairs(get):

    import numpy as np

    idx = get("index")
    query = {"1": {2.05: None}, "2": {3.0: None}}
    d = np.array([2.0, 2.01, 2.12, 2.11, 2.08, 1.9, 2.0, 2.8])
    f = np.array([0, 0, 1, 1, 2, 2, 3, 4])
    p = np.array([0, 0, 0, 0, 1, 1, 1, 2])
    table = idx.make(d, f, p, np.ones(8, dtype=int), query)
    assert table["1"]["sorted_minima"] == [1.9, 2.0, 2.8]
    m = query["1"][2.05]
    assert (m["contacts"], m["frames"], m["pairs"], m["near"], m["reach"]) == (8, 5, 3, 2, 2)
    assert query["2"][3.0]["region"] == "absent"


def example(screen):
    return dict(
        units=["angstrom", "e", "kcal/mol"],
        initial=[[8, 0, 0], [0, 0, 0], [2.4, 0, 0]],
        short_range_release=screen.FULL,
        molecules={
            "left": {"z": [1, 35], "category": [0, 11]},
            "right": {"z": [15], "category": [12]},
        },
    )


def test_mapped_order_and_optional_class(get, tmp_path):
    s = get("screen")
    data = example(s)
    file = tmp_path / "parameters.json"
    book = {"groups": {k: {"all": {}} for k in s.distances.LEVELS}}
    for full in (True, False):
        if not full:
            del data["short_range_release"]
        file.write_text(json.dumps(data))
        result = list(s.screen(book, s.load(file)))
        assert len(result) == 1
        r = result[0]
        assert r["maps"] == [2, 1] and r["elements"] == ["Br", "P"] and r["distance_A"] == 2.4
        assert ("class" in r["counts"]) == full
        assert r["counts"]["element"]["region"] == "absent"
    (tmp_path / "deck.json").write_text('{"parameters":"stale"}')
    with pytest.raises(ValueError, match="摘要"):
        s.load(file)


def test_equal_distances_use_lexicographic_maps(get):
    screen = get("screen")
    book = {"groups": {"element": {"all": {}}}}
    bodies = {
        "left": [(35, None, [1, 0, 0]), (8, None, [0, 1, 0])],
        "right": [(15, None, [0, 2, 0]), (17, None, [2, 0, 0]), (6, None, [0, 0, 0])],
    }
    (result,) = screen.screen(book, bodies)
    assert result["maps"] == [1, 2]
    assert result["elements"] == ["Br", "Cl"]
    assert result["distance_A"] == 1.0
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize(
    "malformed", ["units", "periodic", "category", "shape", "order", "nan", "size"]
)
def test_reject_stale_inputs(get, tmp_path, malformed):
    s = get("screen")
    p = example(s)
    if malformed == "units":
        p["units"][0] = "nm"
    elif malformed == "periodic":
        p["box"] = [5, 5, 5]
    elif malformed == "category":
        p["molecules"]["right"]["category"] = [16]
    elif malformed == "shape":
        p["initial"][2].pop()
    elif malformed == "order":
        p["molecules"] = dict(reversed(p["molecules"].items()))
    elif malformed == "nan":
        p["initial"][2][0] = float("nan")
    elif malformed == "size":
        p["initial"].pop()
    a = tmp_path / "params.json"
    a.write_text(json.dumps(p))
    with pytest.raises(ValueError):
        s.load(a)
