"""Fixed polar cell requests for engineering validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from nonbonded.identity import digest, read, save
from polar_box import export

WATER = "0f495b5602d53a4ea75ec64934e110550012710f8c14a2758e6fe32e8f61612a"
MIX = "75ba4172c83eca6e00d208e599f79f14ff45f7b2d16f68b7d35c105248cc437e"


def inputs(previous, name, steps):
    folder = previous / "cases/26A"
    if name == "water":
        molecules = read(folder / "water3-mutual/request.json", WATER)["molecules"]
        (smiles,) = {m["smiles"] for m in molecules}
        copies = np.array([m["xyz"] for m in molecules]) + [1.3, 2.4, 3.5]
        templates = [dict(name="water", smiles=smiles, copies=copies.tolist())]
        side = 26.0
    else:
        req = read(folder / "mix/request.json", MIX)
        templates = req["templates"]
        side = req["box_A"]
        if name == "shifted":
            for r in templates:
                r["copies"] = (np.array(r["copies"]) + [4.85, -11.225, 1.4]).tolist()
        elif name == "reordered":
            templates = templates[::-1]
            for r in templates:
                r["copies"] = (np.array(r["copies"][::-1]) + [side, -side, 2 * side]).tolist()
        elif name != "mix":
            raise ValueError("Unknown fixture")
    return dict(
        mode="mutual",
        solver="amoeba-pme",
        steps=steps,
        save_every=max(1, steps // 8),
        templates=templates,
        box_A=side,
    )


def build(root, previous, version, stage, mesh):
    if digest(root / "evidence/spec.md") != export.SPEC:
        raise ValueError("Missing criteria")
    dry = stage.startswith("pilot")
    runs = ("water", "mix") if dry else ("water", "mix", "shifted", "reordered")
    folder = root / "cases" / version / stage
    dest = {}
    for name in runs:
        req = inputs(previous, name, 0 if dry or name in ("shifted", "reordered") else 16)
        export.execute(previous / "weights", req, version, folder / name, mesh=mesh)
        dest[name] = digest(folder / name / "inference.json")
        print(name, dest[name], flush=True)
    print(
        save(
            folder / "index.json",
            dict(
                stage=stage,
                version=version,
                spec=export.SPEC,
                mesh=mesh,
                signed=export.weights.SEALED[version],
                cases=dest,
                program=digest(Path(export.__file__)),
                fixtures=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous"):
        p.add_argument(k, type=Path)
    p.add_argument("version")
    p.add_argument("stage")
    p.add_argument("mesh", nargs=2, type=int)
    torch.set_num_threads(1)
    build(**vars(p.parse_args()))
