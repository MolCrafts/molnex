"""Panel provenance, geometry-only selection and in-memory label conversion."""

from __future__ import annotations

import io
import os
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from pretest import panel


def test_spice_units_centering_and_negative_gradient():
    xyz = np.array([[[0, 0, 0], [1.4, 0, 0]], [[0, 0, 0], [1.5, 0, 0]]])
    smiles = "[H:1][H:2]"
    _, mol = panel.chemistry.prepare(smiles)
    row = dict(smiles=smiles, frames=2, z=[1, 1], bonds=[[0, 1]])
    item = panel.Item("spice", "fit", panel.group_key(mol), "a", row)
    with h5py.File(io.BytesIO(), "w") as g:
        g["smiles"] = [smiles]
        g["subset"] = ["SPICE PubChem test"]
        g["atomic_numbers"] = row["z"]
        g["conformations"] = xyz
        g["conformations"].attrs["units"] = "bohr"
        g["dft_total_energy"] = [-1.0, -0.5]
        g["dft_total_energy"].attrs["units"] = "hartree"
        g["dft_total_gradient"] = xyz
        g["dft_total_gradient"].attrs["units"] = "hartree/bohr"
        _, _, x = panel._coordinates(item, g)
        labels = panel._labels(item.domain, g, x, row["z"])
        np.testing.assert_allclose(
            labels.positions, (xyz - xyz.mean(1, keepdims=True)) * 0.529177210903
        )
        np.testing.assert_allclose(labels.energies, np.array([-0.25, 0.25]) * 627.5094740631)
        np.testing.assert_allclose(labels.forces, -xyz * 627.5094740631 / 0.529177210903)
        g["dft_total_gradient"].attrs["units"] = "hartree/angstrom"
        with pytest.raises(ValueError, match="dft_total_gradient"):
            panel._labels(item.domain, g, x, row["z"])
        g["atomic_numbers"][0] = 6
        with pytest.raises(ValueError, match="atom order"):
            panel._coordinates(item, g)


def test_scan_constraint_order_and_signed_forces():
    x = np.zeros((12, 4, 3))
    f = np.arange(x.size, dtype=float).reshape(x.shape)
    with h5py.File(io.BytesIO(), "w") as g:
        for i in range(len(x)):
            frame = g.create_group(f"constraint {i}")
            frame["energy"] = float(i)
            frame["forces"] = f[i]
        labels = panel._labels("scan", g, x, [6] * 4)
        np.testing.assert_array_equal(labels.energies, np.arange(12) - 5.5)
        np.testing.assert_array_equal(labels.forces, f)
        g["constraint 7/forces"][0, 0] = np.nan
        with pytest.raises(ValueError, match="Nonfinite labels"):
            panel._labels("scan", g, x, [6] * 4)


def test_reject_entire_request_before_reading_any_labels(monkeypatch):
    item = panel.Item("scan", "fit", "key", "uid", {"frames": 6})
    first = replace(item, uid="first", key="first-key")
    monkeypatch.setattr(panel, "select", lambda runtime: ([first, item], {}))
    monkeypatch.setattr(panel, "_sources", lambda *args: pytest.fail("Unexpected data access"))
    for bad in (
        replace(item, uid="other"),
        replace(item, split="common"),
        replace(item, key="other"),
        replace(item, row={"frames": 7}),
        first,
    ):
        with pytest.raises(ValueError, match="pretest record"):
            list(panel.load(Path("."), [first, bad]))


def test_registered_panel_uses_coordinates_only(monkeypatch):
    root = Path(os.environ.get("MOLNEX_PRETEST_RUNTIME", panel.registry.runtime()))
    if "MOLNEX_PRETEST_RUNTIME" not in os.environ and not (root / panel.INDEX).exists():
        pytest.skip("Set MOLNEX_PRETEST_RUNTIME to the registered corpus runtime")
    access = h5py.Group.__getitem__
    visited = set()

    def geometry_only(group, key):
        if group.name == "/":
            visited.add(key)
        assert key.split("/")[-1] not in {
            "energy",
            "forces",
            "dft_total_energy",
            "dft_total_gradient",
            "formation_energy",
        }
        return access(group, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", geometry_only)
    items, proof = panel.select(root)
    assert len(items) == len({it.key for it in items}) == len({it.uid for it in items}) == 214
    assert sum(it.row["frames"] for it in items) == 7821
    assert (
        proof["drawn_sha256"] == "a572cf47c8ba3be0efc138fdb13ee028095e009304ecf7961496ce1168dfcf04"
    )
    assert (
        proof["selection_sha256"]
        == "65141f72f5cfdd37ff63139934d7449215d7f6c20af9001b6dab204c0187fab1"
    )
    assert (
        proof["drawn_coordinates_sha256"]
        == "27877aa5869412233eb07d93d3547da66b5bb030a1d1f18893484a341f4e66ba"
    )
    assert {
        name: (row["drawn"], row["selected"], row["frames"])
        for name, row in proof["counts"].items()
    } == {
        "spice/fit": (32, 32, 1600),
        "spice/dev": (12, 12, 600),
        "spice/common": (64, 64, 3199),
        "scan/fit": (32, 32, 768),
        "scan/dev": (12, 12, 288),
        "scan/common": (64, 62, 1366),
    }
    skipped = {r["uid"]: r["frame_indices_zero_based"] for r in proof["exclusions"]}
    assert skipped == {
        "16a491d2291552b1bbbe3bb7c4dd1c52": list(range(7, 18)),
        "d1d0b3055f78570f84c80970277990b6": list(range(6, 17)),
    }
    assert visited == {it.uid for it in items} | set(skipped)
    assert all("double-bond stereo" in r["reason"] for r in proof["exclusions"])
    groups = panel.registry.Registry(root / panel.INDEX / panel.registry.NAME, panel.registry.INDEX)
    roles = panel.spice._read(root / panel.INDEX / panel.spice.NAME, panel.spice.INDEX)
    for item in items:
        native, mask = groups.entry(item.row["group"])
        assert native == item.key
        assert mask == (panel.registry.FIT if item.split == "common" else 0)
        source = "fit" if item.split == "fit" else "dev"
        if item.domain == "scan":
            assert item.row["split"] == source and native not in roles
        else:
            # R135 took extra_dev from the tail of a preliminary fit pool.
            assert item.row["pool"] == f"extra_{source}"
            assert roles[native] == (panel.spice.FIT if source == "fit" else panel.spice.DEV)
