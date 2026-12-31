"""Reference-conformer examples using the audited periodic input and a small ion pair."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
from periodic_verify import input_data

from conditioned.table import PROFILE, parse_reference
from medium.validate_reference import checked, read
from train import save_json

ORIGINAL = "f167e8ab3b3b532e6de720d3c18b65c9f8d8852e077a8cc77542bb13a18f73ff"


def examples(source, target):
    checked(source / "box/system.data", ORIGINAL)
    spec = read(source / "box.json")
    xyz, bonds = input_data(source / "box")
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite data")
    base = read(source / "box-table.json")
    base["profile"] = PROFILE
    lookup = {v["name"]: v for v in spec["templates"]}
    for item in base["templates"]:
        template = lookup[item["name"]]
        ref = template["reference_ids"]
        if item["smiles"] != template["smiles"] or ref not in item["ids"]:
            raise ValueError("Graph or atom order changed")
        order = np.array(ref) - 1
        if any((i in order) != (j in order) for i, j in bonds):
            raise ValueError("Cross-molecule bond")
        x = xyz[order, 4:7]
        item["reference_angstrom"] = (mp.op.center_points(x)[0]).tolist()
    small = read(source / "table.json")
    small["profile"] = PROFILE
    coords = {
        "WAT": [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.23999, 0.92663, 0.0]],
        "CAT": [
            [0.0, 0.0, 0.0],
            [0.594, 0.594, 0.594],
            [0.594, -0.594, -0.594],
            [-0.594, 0.594, -0.594],
            [-0.594, -0.594, 0.594],
        ],
        "Cl": [[0.0, 0.0, 0.0]],
    }
    for t in small["templates"]:
        t["reference_angstrom"] = coords[t["name"]]
    target.mkdir(parents=True, exist_ok=True)
    for name, data in (("reference-table", small), ("reference-box", base)):
        _, elements, groups, graphs = parse_reference(data)
        print(name, elements, len(groups), sum(len(g["z"]) for g in graphs))
        save_json(data, target / (name + ".json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    examples(a.source, a.target)
