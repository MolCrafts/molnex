"""Apply a static charge table to an existing LAMMPS full-style data file.

Only the fourth token on each Atoms row changes. The source deck retains
its force-field settings and topology. Use the original LAMMPS input deck.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from export_lammps import PROFILE, apply_templates, fail, layout
from native_tables.frames import patch
from packed import sha
from predict import load_model
from train import read_json, save_json

FULL_PROFILE = "lammps-real-full-charge-v1"


def read_system(raw, req):
    if req.get("profile") != FULL_PROFILE:
        fail("E_PROFILE", "Expected an existing real-unit full-style system")
    frame = mp.io.read_lammps_data(raw, atom_style="full")
    a = frame["atoms"]
    core = ("id", "type_id", "charge", "mass", "x", "y", "z")
    if not {*core, "mol_id"} <= set(a.keys()) or "bonds" not in frame.keys():
        fail("E_NATIVE", "Missing full-style atom or bond data")
    simple = mp.Frame({"atoms": mp.Block({k: np.asarray(a[k]) for k in core})})
    request = dict(req, profile=PROFILE)
    rows, groups = layout(simple, request)
    bonds = frame["bonds"]
    actual = [
        tuple(sorted((int(i), int(j))))
        for i, j in zip(bonds["atomi"], bonds["atomj"], strict=True)
    ]
    expected = []
    positions = np.column_stack([a[k] for k in "xyz"])
    charges = np.asarray(a["charge"])
    for group in groups.values():
        for name, ids, mol, _ in group:
            loc = [rows[k] for k in ids]
            if abs(charges[loc].sum() - chemistry.net_charge(mol)) > 1e-4:
                fail("E_NET", f"Initial charge disagrees with formal charge in {name}")
            for b in mol.bonds:
                i, j = loc[b.itom.row], loc[b.jtom.row]
                expected.append(tuple(sorted((i, j))))
    if req["mode"] in ("project", "project_body") and expected:
        lengths = mp.Box(mp.core.Cell.undefined()).bond_lengths(positions, expected)
        if not ((lengths > 0.3) & (lengths < 3.5)).all():
            fail(
                "E_GEOMETRY",
                "Provide intact, unwrapped molecular coordinates in angstroms",
            )
    if sorted(expected) != sorted(actual):
        fail("E_BONDS", "Engine bonds and mapped graphs disagree")
    return simple, request, rows, groups


def overlay(source, request_file, checkpoint, destination):
    if destination.exists():
        raise FileExistsError(destination)
    raw = source.read_bytes()
    declared = read_json(request_file)
    frame, request, rows, groups = read_system(raw, declared)
    note = {}
    if checkpoint.is_dir():
        from routed.shards import read
        from specialize import requested_elements

        model, subset = read(checkpoint, requested_elements(declared))
        arm, digest = model.arm, subset["source"]
        note.update(frozen_parent=subset["parent"], subnetwork=subset)
    else:
        model, arm = load_model(checkpoint)
        digest = sha(checkpoint)
        if arm in ("b7s", "b7e"):
            info = read_json(checkpoint.with_name("complete.json"))
            note["frozen_parent"] = info["parent"]
            if "subset" in info:
                note["subnetwork"] = info["subset"]
    if arm in ("b7s", "b7e"):
        note.update(charge_target="effective", offline_multipoles=False)
    q, mapping = apply_templates(frame, request, model, rows, groups)
    a = frame["atoms"]
    values = {int(k): float(v) for k, v in zip(a["id"], q, strict=True)}
    updated = patch(raw, values)
    back = mp.io.read_lammps_data(updated, atom_style="full")
    for k in a.keys():
        expected = q if k == "charge" else a[k]
        if not np.array_equal(back["atoms"][k], expected):
            fail("E_IO", f"Read-back changed {k}")
    previous = {int(k): float(v) for k, v in zip(a["id"], a["charge"], strict=True)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)
        (folder / "system.data").write_bytes(updated)
        (folder / "charges.tsv").write_text(
            "id\tq_before_e\tq_after_e\n"
            + "".join(f"{k}\t{previous[k]:.17g}\t{values[k]:.17g}\n" for k in sorted(values))
        )
        save_json(mapping, folder / "mapping.json")
        save_json(
            dict(
                profile=FULL_PROFILE,
                arm=arm,
                mode=request["mode"],
                units="real",
                inputs=dict(source=sha(source), request=sha(request_file), model=digest),
                files={p.name: sha(p) for p in sorted(folder.iterdir())},
                net=float(q.sum()),
                molecules=len(mapping["instances"]),
                inferences=len(mapping["templates"]),
                scope="Charges changed. Retain original topology, input and settings.",
                **note,
            ),
            folder / "manifest.json",
        )
        os.rename(folder, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("source", "request", "checkpoint", "destination"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    overlay(args.source, args.request, args.checkpoint, args.destination)
