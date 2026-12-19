"""Static R1 charge attachment uses IDs, molecular identity and row-indexed bonds."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import molpy as mp
import numpy as np
import pytest

SITES = {
    1: (8, -0.5, "water", 1, 1),
    2: (1, 0.25, "water", 1, 2),
    3: (1, 0.25, "water", 1, 3),
    4: (17, -1.0, "ion", 1, 1),
}
EDGES = {(1, 2), (1, 3)}
TYPES = {"1": 8, "2": 1, "3": 17}


@pytest.fixture
def binding(monkeypatch):

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/general_ff"))
    return importlib.import_module("molpy_check.bind_frame")


def frame():
    f = mp.core.Frame()
    a = mp.core.Block()
    for k, seq in {"id": [4, 3, 1, 2], "mol_id": [17, 71, 71, 71], "type_id": [3, 2, 1, 2]}.items():
        a.insert(k, np.array(seq, dtype=np.uint32))
    f["atoms"] = a
    b = mp.core.Block()
    b.insert("atomi", np.array([1, 2], dtype=np.uint32))
    b.insert("atomj", np.array([2, 3], dtype=np.uint32))
    f["bonds"] = b
    return f


def test_unsorted_atom_ids(binding):
    f = frame()
    expected = [-1.0, 0.25, -0.5, 0.25]
    np.testing.assert_array_equal(binding.aligned(f, SITES, EDGES, TYPES), expected)
    with pytest.raises(ValueError, match="atomic_number"):
        binding.aligned(f, SITES, EDGES, None)
    f["atoms"].insert("atomic_number", np.array([17, 1, 8, 1], dtype=np.uint64))
    np.testing.assert_array_equal(binding.aligned(f, SITES, EDGES, None), expected)
    np.testing.assert_array_equal(binding.aligned(f, SITES, EDGES, TYPES), expected)
    with pytest.raises(ValueError, match="conflicting"):
        binding.aligned(f, SITES, EDGES, {**TYPES, "3": 16})


@pytest.mark.parametrize(
    "section,key,i,bad",
    [
        ("atoms", "id", 2, 4),
        ("atoms", "type_id", 1, 3),
        ("atoms", "mol_id", 0, 71),
        ("atoms", "mol_id", 1, 17),
        ("bonds", "atomi", 0, 0),
        ("bonds", "atomj", 1, 4),
        ("bonds", "atomj", 1, 1),
    ],
)
def test_invalid_mapping(binding, section, key, i, bad):
    f = frame()
    f[section][key][i] = bad
    with pytest.raises(ValueError):
        binding.aligned(f, SITES, EDGES, TYPES)


def test_wrong_number_of_bonds(binding):
    with pytest.raises(ValueError, match="Missing"):
        binding.aligned(frame(), SITES, EDGES | {(2, 3)}, TYPES)


@pytest.mark.parametrize(
    "types", [{**TYPES, 1: 8}, {"-1": 8}, {"01": 8}, {1: True}, {True: 1}, {1: 119}, {}]
)
def test_bad_type_map(binding, types):
    with pytest.raises(ValueError):
        binding.aligned(frame(), SITES, EDGES, types)


def test_copy_and_profile(binding, tmp_path, monkeypatch):
    path = tmp_path / "export.json"
    report = dict(
        model="b8m",
        profile="lammps-real-fixed-table-v1",
        variant="charge_table",
        flags=dict(permanent_rank=0, polarization=False, penetration=False),
        weight_manifest=binding.R1,
        subnetwork=dict(manifest=binding.R1, arm="b8m", profile="effective", elements=[1, 8, 17]),
    )
    path.write_text(json.dumps(report))
    monkeypatch.setattr(
        binding, "mapping", lambda table: (SITES, EDGES, binding.checksum(path.read_bytes()))
    )
    f = frame()
    out = binding.with_r1_charges(f, tmp_path, type_elements=TYPES)
    assert "charge" not in f["atoms"].keys()
    np.testing.assert_array_equal(out["atoms"]["charge"], [-1.0, 0.25, -0.5, 0.25])
    report["flags"]["polarization"] = True
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="R1"):
        binding.with_r1_charges(f, tmp_path, type_elements=TYPES)
