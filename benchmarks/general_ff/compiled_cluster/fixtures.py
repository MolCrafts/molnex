"""Internal, reproducible molecule and order checks using only the earlier export examples."""

from __future__ import annotations

from copy import deepcopy

import molpy as mp
import numpy as np

import chemistry
from compiled_cluster import mapping
from nonbonded.identity import digest, read
from split_readout.kernel import checked

ABC = "6568d19bd63871b502ff4a5a3c8737b2b9aa8e49b43e2dd4afcd99a8208a1825"
BW = "b94c2405a4a28c622871e15166c52d2c95ff5f0ae8b3f118174a9eeeee6c76de"


def remap(row):
    mol = chemistry.read_graph(row["smiles"])
    rows = mp.core.AtomMap.from_molecule(mol).rows
    mp.core.AtomMap.from_rows(rows[::-1]).assign(mol)
    return dict(
        smiles=mp.io.smiles.write_smiles(
            mol, canonical=False, hydrogens="organic_subset", include_stereo=True
        ),
        xyz=row["xyz"][::-1],
    )


def groups(root):
    checked(digest(root / "evidence/spec.md") == mapping.PLAN, "Unknown multi-template design")
    a, b, c = read(root / "evidence/trimer.json", ABC)["molecules"]
    butane, water = read(root / "evidence/butane.json", BW)["molecules"]
    checked(a["smiles"] == b["smiles"] != c["smiles"], "Unexpected repetition")
    vector = np.array([0.47, 0.99, -0.48])
    rot = mp.op.rotvec_to_matrix(vector)
    changed = [remap(c), remap(b), a]
    rotated = [
        dict(
            s,
            xyz=mp.op.transform_points(
                np.asarray(s["xyz"], dtype=float), rot, [3.0, -1.0, 2.0]
            ).tolist(),
        )
        for s in (a, b, c)
    ]
    waters = []
    coord = np.asarray(water["xyz"], dtype=float)
    centered = mp.op.transform_points(coord, np.eye(3), -coord[0])
    for k, shift in enumerate(([0.0, 0.0, 0.0], [3.1, 0.0, 0.0], [1.55, 2.75, 0.0])):
        xyz = mp.op.transform_points(centered, mp.op.rotvec_to_matrix(-k * vector), shift)
        waters.append(dict(water, xyz=xyz.tolist()))
    return dict(
        abc=[a, b, c],
        ab=[a, b],
        bc=[b, c],
        ca=[c, a],
        remap=changed,
        rotated=rotated,
        www=waters,
        bw=[butane, water],
    ), rot


def request(molecules, arm):
    return dict(molecules=deepcopy(molecules), branch=arm, steps=0, profile="gas16")
