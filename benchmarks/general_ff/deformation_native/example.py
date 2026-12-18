"""Small original, reproducible, unlabeled examples. Only generation needs weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
from scale_panel import alt_geometry

import chemistry
from deformation_native import codec, export
from field_response.common import digest, require, save
from permanent_export import topology

EXAMPLES = {"amide": "CC(=O)N", "alcohol": "CCO", "amine": "NCCO"}


def make_molecule(smi):
    m = mp.perceive.add_hydrogens(chemistry.read_graph(smi))
    mp.core.AtomMap.identity(m.n_atoms).assign(m)
    mapped = mp.io.smiles.write_smiles(
        m, canonical=False, hydrogens="explicit_all", include_stereo=True
    )
    geom, err = alt_geometry(m)
    require(err is None, "Example geometry unavailable")
    return mapped, [a["atomic_number"] for a in m.atoms], np.asarray(geom["x"])


def samples():
    examples = {k: make_molecule(v) for k, v in EXAMPLES.items()}
    smi = {k: v[0] for k, v in examples.items()}
    pts = []
    for n, (name, offset) in enumerate(
        (
            ("amide", (0, 0, 0)),
            ("amine", (7.1, 0.4, 0.3)),
            ("alcohol", (-0.5, 6.8, -0.3)),
            ("alcohol", (7.1, 7.2, -0.1)),
        )
    ):
        _, z, x = examples[name]
        xyz = x + offset
        atoms = [[i, a, *v.tolist()] for i, (a, v) in enumerate(zip(z, xyz, strict=True), 1)]
        pts.append(dict(template=name, atoms=atoms[::-1] if n % 2 else atoms))
    flags = dict(nh2=False, penetration=False, polarization=False, short_range="off")
    return smi, flags, dict(steps=0, instances=pts)


def generate(root, source, dev):
    templates, flags, request = samples()
    root.mkdir(parents=True)
    inputs = save(root / "poses.json", request)
    summary = {}
    for rank in (1, 2):
        config = dict(**flags, permanent_rank=rank, templates=templates)
        save(root / f"rank{rank}.json", config)
        top = topology.decode(config)
        dst = root / f"rank{rank}"
        info = export.generate(top, source, dev, codec.ARMS, dst)
        runs = {}
        for arm, on in (("all", True), ("local", True), ("all", False)):
            name = arm if on else "off"
            runs[name] = export.render(dst / arm, request, dst / ("deck_" + name), on)
        summary[str(rank)] = dict(tables=info, decks=runs)
    return save(
        root / "examples.json", dict(program=digest(__file__), inputs=inputs, results=summary)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dev"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(generate(a.root, a.source, a.dev))
