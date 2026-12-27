"""Verify R1 table binding against independent, serialized data-file binding."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import molpy as mp
import numpy as np
from bind_frame import with_r1_charges
from example_frame import native_step

from bind_charges import bind
from native_tables import frames


def unchanged(a, b, except_charge=False):
    if a.box.volume() != b.box.volume() or sorted(a.keys()) != sorted(b.keys()):
        raise ValueError("Changed topology")
    np.testing.assert_array_equal(a.box.corners(), b.box.corners())
    for section in a.keys():
        if sorted(a[section].keys()) != sorted(b[section].keys()):
            raise ValueError("Changed columns")
        for key in a[section].keys():
            if not (except_charge and (section, key) == ("atoms", "charge")):
                np.testing.assert_array_equal(a[section][key], b[section][key])


def run(origin, export, system, out):
    base = out / "kit"
    inputs = base / "inputs"
    inputs.mkdir(parents=True)
    (base / "reference").mkdir()
    (base / "tables").mkdir()
    data = inputs / "system.data"
    types = inputs / "box-types.json"
    settings = inputs / "system.in.settings"
    shutil.copyfile(origin / "box-types.json", types)
    shutil.copyfile(system / "decks/64/system.in.settings", settings)
    orig = mp.io.read_lammps_data(origin / "box/system.data", atom_style="full")["atoms"]
    start = mp.io.read_lammps_data(system / "decks/64/system.data", atom_style="full")
    for key in ("id", "mol_id", "type_id"):
        np.testing.assert_array_equal(orig[key], start["atoms"][key])
    if len(orig["id"]) != 7800:
        raise ValueError("Changed atom count")
    start["atoms"]["charge"] = orig["charge"]
    data.write_bytes(frames.encode(start, amoeba=False))
    frame = mp.io.read_lammps_data(data, atom_style="full")
    elem = json.loads(types.read_text())
    output = {}
    for mode in ("effective", "point"):
        root = base / "tables" / mode
        shutil.copytree(export / ("box-table-" + mode), root)
        dest = out / (mode + ".data")
        summary = bind(root, data, types, dest)
        serialized = mp.io.read_lammps_data(dest, atom_style="full")
        charged = with_r1_charges(frame, root, type_elements=elem)
        unchanged(mp.io.read_lammps_data(data, atom_style="full"), frame)
        unchanged(frame, charged, True)
        unchanged(charged, serialized)
        q = np.asarray(charged["atoms"]["charge"]).copy()
        if np.array_equal(q, frame["atoms"]["charge"]):
            raise ValueError("Not a charge replacement")
        reference = native_step(serialized, settings)
        actual = native_step(charged, settings)
        unchanged(mp.io.read_lammps_data(data, atom_style="full"), frame)
        np.testing.assert_array_equal(actual[:, 3], q)
        np.testing.assert_array_equal(reference, actual)
        if mode == "effective":
            baseline = np.load(system / "trial/mp1v3/state.npy", allow_pickle=False)
            np.testing.assert_array_equal(baseline, actual)
        if not np.isfinite(actual).all():
            raise ValueError("Invalid frame")
        np.save(base / "reference" / (mode + ".npy"), reference, allow_pickle=False)
        info = dict(
            summary,
            energy=charged.meta["energy"],
            kinetic=charged.meta["kinetic"],
            max_charge_change=float(np.max(np.abs(q - frame["atoms"]["charge"]))),
            max_state_error=float(np.max(np.abs(actual - reference))),
        )
        print(mode, info, flush=True)
        output[mode] = info
    (base / "reference/verification.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("origin", "export", "system", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
