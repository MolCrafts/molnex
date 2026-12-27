"""Check the frozen transfer strata without requiring training data."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

import packed


@pytest.fixture
def audit(monkeypatch):
    base = Path(packed.__file__).parent
    for name in ("scaling", "transfer"):
        monkeypatch.syspath_prepend(str(base / name))
    return importlib.import_module("audit_challenge")


def test_distinct_graphs_and_pinned_data(audit, monkeypatch, tmp_path):
    graph = []
    for band, charge in zip(audit.BANDS, [0, 0, 0, 0, 0, 0, 1, -1, 2, -2], strict=True):
        for i in range(16):
            graph.append(dict(uid=f"{band}_{i}", group=str(len(graph)), net=charge, band=band))
    a = tmp_path / "selection.json"
    b = tmp_path / "points.npz"
    c = tmp_path / "panel.json"
    a.write_text("{}")
    b.write_bytes(b"original points")
    monkeypatch.setattr(audit, "SELECTION", audit.digest(a))
    data = dict(
        selection=audit.SELECTION,
        scales=[1, 1.2, 1.6, 2.0],
        records=graph,
        points_sha256=audit.digest(b),
    )
    c.write_text(json.dumps(data))
    monkeypatch.setattr(audit, "PANEL", audit.digest(c))
    assert audit.panel(tmp_path) == data
    graph[-1]["group"] = graph[0]["group"]
    c.write_text(json.dumps(data))
    monkeypatch.setattr(audit, "PANEL", audit.digest(c))
    with pytest.raises(ValueError, match="Unexpected"):
        audit.panel(tmp_path)
    b.write_bytes(b"other points")
    with pytest.raises(ValueError, match="Digest"):
        audit.panel(tmp_path)


def test_strata_and_exclusions(audit):

    pytest.importorskip("h5py")
    panel = importlib.import_module("challenge_panel")
    assert audit.BANDS == panel.BANDS
    new = "absent_from_0"
    assert list(panel.strata(4, new, 0, [6] * 6 + [53] + [1] * 3)) == ["I"]
    assert not list(panel.strata(3, new, 0, [6] * 6 + [53] + [1] * 3))
    assert not list(panel.strata(5, "historic", -2, [6] * 8))
    assert list(panel.strata(3, "early", 2, [6] * 8)) == ["cation2"]
    assert list(panel.strata(7, new, -1, [6] * 19 + [1] * 20)) == ["large_negative"]
    pools = {
        band: {band + str(i): dict(group=band + str(i)) for i in range(17)} for band in panel.BANDS
    }
    blocked = {band + "0" for band in panel.BANDS}
    first = list(panel.draw(pools, blocked))
    assert first == list(panel.draw(pools, blocked))
    assert len(first) == len({row["group"] for row in first}) == 160
    assert not any(row["group"] in blocked for row in first)
    with pytest.raises(ValueError, match="Insufficient"):
        list(panel.draw(pools, blocked | {"Br1"}))
