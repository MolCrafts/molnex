"""Portable rigid-water archive, atom records, and safeguards for static replay."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/general_ff"))
    loader = importlib.import_module("rank_water.snapshot")
    name = "P-1137-36864-PS"
    location = tmp_path / "snapshots" / name
    location.mkdir(parents=True)
    (tmp_path / "assets").mkdir()
    stamps = {}
    for key in loader.INPUTS:
        b = b"run 0\n" if key == "system.in" else key.encode()
        sha = hashlib.sha256(b).hexdigest()
        (tmp_path / "assets" / sha).write_bytes(b)
        stamps[key] = sha
    doc = dict(inputs=stamps, trial=dict(name=name, steps=0), exit=0, pass_native=True)
    status = location / "status.json"
    status.write_text(json.dumps(doc))
    return loader.materialize, name, doc, status


def test_restore_only_verified_static_inputs(archive, tmp_path):
    load, name, doc, _ = archive
    dest = tmp_path / "new"
    assert load(tmp_path, name, dest) == doc["inputs"]
    assert (dest / "system.in").read_bytes() == b"run 0\n"
    with pytest.raises(FileExistsError):
        load(tmp_path, name, dest)


@pytest.mark.parametrize(
    "bad",
    ["../P-1137-36864-PS", "S-137-32768-SS", "P-137-65535-P1", "P-2137-36864-S2", "P-4-65536-PP"],
)
def test_only_measured_steps_and_combinations(archive, tmp_path, bad):
    load, _, _, _ = archive
    with pytest.raises(ValueError, match="Expected a case"):
        load(tmp_path, bad, tmp_path / "new")


@pytest.mark.parametrize("issue", ["corrupt", "path", "integration", "extra", "exit", "mismatch"])
def test_reject_incomplete_or_changed_snapshots(archive, tmp_path, issue):
    load, name, doc, status = archive
    inputs = doc["inputs"]
    if issue == "corrupt":
        (tmp_path / "assets" / inputs["system.table"]).write_bytes(b"changed")
    elif issue == "path":
        inputs["system.prm"] = "../other"
    elif issue == "integration":
        code = b"run 64\n"
        sha = hashlib.sha256(code).hexdigest()
        (tmp_path / "assets" / sha).write_bytes(code)
        inputs["system.in"] = sha
    elif issue == "extra":
        inputs["../outside"] = inputs["system.data"]
    elif issue == "exit":
        doc["exit"] = 6
    else:
        doc["trial"]["steps"] = 65536
    status.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        load(tmp_path, name, tmp_path / "new")
    assert not (tmp_path / "new").exists()
