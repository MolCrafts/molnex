"""Matched geometric controls for the offline exporter. No experimental targets."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_release import export, weights
from native_release.parity import SPEC
from native_tables import examples, inference
from nonbonded.identity import digest, read, save


def casebook():
    mix = examples.mixture()
    shapes = {}
    for t in mix["templates"]:
        x = np.asarray(t["copies"][0], dtype=float)
        center = 1 if t["name"] == "formate" else 0
        shapes[t["name"]] = t["smiles"], mp.op.transform_points(x, np.eye(3), -x[center])

    def body(s, origin, turn=0.0):
        matrix = mp.op.axis_angle([0, 0, 1], turn)
        return dict(
            smiles=shapes[s][0], xyz=mp.op.transform_points(shapes[s][1], matrix, origin).tolist()
        )

    x = body("water", [0.0, 0.0, 0.0])
    y = body("water", [2.9, 0.1, 0.0])
    z = body("water", [1.2, 2.75, 0.3], -1.9)
    tri = [x, y, z]
    ionic = [
        body("ammonium", [0.0, 0.0, 0.0]),
        body("formate", [4.15, 0.15, 0.1]),
        body("water", [1.2, 3.2, 0.2], -1.1),
        body("methanol", [0.4, -3.7, 0.7], -0.3),
    ]
    with_shift = [
        dict(
            g,
            xyz=mp.op.transform_points(np.asarray(g["xyz"]), np.eye(3), [1.2, -0.75, 3.8]).tolist(),
        )
        for g in reversed(ionic)
    ]
    neutral = [x, body("methanol", [3.45, 0.2, 0.5], 0.4), body("water", [8.95, 1.3, 0.2])]
    entries = {}
    for mode in weights.MODES:
        for name, mols, steps in (
            ("pair", [x, y], 128),
            ("water3", tri, 128),
            ("mixed", neutral, 128),
            ("ionic", ionic, 128),
            ("moved", with_shift, 0),
        ):
            entries[name + "-" + mode] = dict(molecules=mols, mode=mode, steps=steps)
    entries["mix"] = dict(mix, method="molecular")
    entries["mesh"] = dict(mix, method="molecular", solver="pppm")
    eth = examples.ethanol()
    entries["ethanol"] = dict(eth, steps=128, save_every=8, method="molecular")
    return entries


def make(root, version):
    if digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Mismatched native spec")
    path = root / "cases" / version
    path.mkdir(exist_ok=False)
    book = casebook()
    details = {}
    for mode in weights.MODES:
        requests = {k: r for k, r in book.items() if r["mode"] == mode}
        # Each group is replayed with its exact chemistry slice, including H/O only.
        domains = sorted({tuple(export.decode(req)[0]) for req in requests.values()})
        for z in domains:
            with tempfile.TemporaryDirectory() as tmp:
                small = Path(tmp) / "slice"
                plan = weights.plan(root / "weights", version, mode, z)
                inference.copy_selection(root / "weights", small, plan)
                loaded = weights.load(small, plan)
                for name, req in requests.items():
                    elements, items = export.decode(req)
                    if tuple(elements) != z:
                        continue
                    dest = path / name
                    info = export.render(dest, req, items, loaded, plan)
                    spec = read(dest / "deck.json", info["deck"])
                    details[name] = digest(dest / "inference.json")
                    print(
                        name,
                        info["graphs"],
                        info["copies"],
                        spec["curves"],
                        spec.get("pairs"),
                        flush=True,
                    )
    if set(details) != set(book):
        raise ValueError("Missing deck")
    print(
        save(
            path / "index.json",
            dict(
                spec=SPEC,
                code=digest(Path(__file__)),
                release=weights.SEALED[version],
                decks=details,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("version", choices=weights.SEALED)
    torch.set_num_threads(1)
    make(**vars(p.parse_args()))
