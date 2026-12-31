"""Choose all mapped poses at least 0.1 angstrom away from every parameterization input."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from chemistry import mapped_mol
from conditioned.molecular_tables import alternatives
from consensus.anchored import SPEC
from consensus.coordinates import align_rmsd
from consensus.measure import PANELS
from consensus.prepare import read_inputs, read_receipt
from medium.validate_reference import checked, digest, read
from reference import points
from train import save_json

SEAL = "fe90880396702b3b7fd224c37005ce7a71b312a7791c6bbc9dc4a74cf66ee162"
LIMIT = 0.1


def symmetric(smiles, z, x, candidates):
    original = mapped_mol(smiles)
    mp.core.AtomMap.identity(original.n_atoms).assign(original)
    mol = mp.perceive.remove_hydrogens(original)
    # Double-bond stereo can require a retained explicit hydrogen. Keep it in
    # the automorphism test and discard it when gathering the heavy atoms.
    heavy = np.flatnonzero(mol.atomic_numbers() > 1).tolist()
    ids = (mol.atoms["atom_map"][heavy] - 1).tolist()
    if ids != np.flatnonzero(np.asarray(z) > 1).tolist():
        raise ValueError("Wrong heavy atom order")
    matches = mp.perceive.perceive_atom_mappings(mol, mol, max_matches=50001)
    if not 1 <= len(matches) <= 50000:
        raise ValueError("Cannot verify molecular symmetry")
    a = np.asarray(x)[ids]
    b = [np.asarray(v)[ids] for v in candidates]
    h = np.ones(len(ids), bool)
    inverse = {v: i for i, v in enumerate(heavy)}
    mappings = {tuple(inverse[m[i]] for i in heavy) for m in matches}
    score = min(align_rmsd(a, p[list(m)], h) for m in mappings for p in b)
    return score, len(mappings)


def choose(graphs, views, original, other):
    rows = []
    matched = []
    for r in graphs:
        uid = r["uid"]
        if r["source"] != "19" or not r["band"].startswith("medium_") or other[uid]["x"] is None:
            continue
        x = other[uid]["x"]
        aux = [v["x"] for v in views[uid]]
        if len(aux) != 8 or any(v is None for v in aux):
            raise ValueError("Different support")
        parent = original[uid]
        if any(parent[k] != r[k] for k in ("group", "z", "net", "smiles")):
            raise ValueError("Reference mismatch")
        candidates = [parent["x"], *aux]
        delta = [align_rmsd(x, v, np.asarray(r["z"]) > 1) for v in candidates]
        matched.append(
            dict(
                uid=uid,
                net=r["net"],
                source=delta[0],
                generated=min(delta[1:]),
                selected=bool(min(delta) >= LIMIT),
            )
        )
        if min(delta) < LIMIT:
            continue
        best, count = symmetric(r["smiles"], r["z"], x, candidates)
        if best > min(delta) + 1e-9:
            raise ValueError("Lost identity operation")
        rows.append(
            dict(
                uid=uid,
                group=r["group"],
                net=r["net"],
                n=len(x),
                source=delta[0],
                generated=min(delta[1:]),
                symmetry=best,
                automorphisms=count,
            )
        )
    if (
        len(matched) != 423
        or len(rows) != 126
        or len(set(r["group"] for r in rows)) != 126
        or Counter(v["net"] for v in rows) != {-1: 38, 0: 60, 1: 28}
    ):
        raise ValueError("Changed sample")
    return rows, matched


def build(a):
    checked(a.root / "initial-spec.md", SPEC)
    read_receipt(a.root / "analysis/frozen.json", SEAL, "anchored.py")
    records = read(checked(a.geometry / "probes/panel.json", PANELS["19"]))["records"]
    parent = {r["uid"]: r for r in records}
    graphs, views = read_inputs(a.ensemble)
    other = alternatives(a.geometry)
    rows, all_valid = choose(graphs, views, parent, other)
    folder = a.root / "probes"
    selection = folder / "selection.json"
    if selection.exists():
        raise FileExistsError(selection)
    chosen = dict(
        code=digest(Path(__file__)),
        seal=SEAL,
        protocol=SPEC,
        threshold=LIMIT,
        all_valid=all_valid,
        records=rows,
    )
    save_json(chosen, selection)
    scales = (1.0, 1.2, 1.6, 2.0)
    mesh = {}
    cases = []
    for s in rows:
        uid = s["uid"]
        row = parent[uid]
        x = np.asarray(other[uid]["x"])
        if (
            not np.isfinite(x).all()
            or np.max(np.abs(x.mean(0))) > 1e-9
            or x.shape != (len(row["z"]), 3)
        ):
            raise ValueError("Coordinates or map changed")
        cases.append(
            dict(
                uid=uid,
                net=row["net"],
                z=row["z"],
                x=x.tolist(),
                band=row["band"],
                group=row["group"],
            )
        )
        for scale in scales:
            mesh[f"{uid}_base_{scale}"] = points(row["z"], x, (scale,), count=80, phase=0.31)
    np.savez(folder / "points.npz", **mesh)
    panel = dict(
        selection=digest(selection),
        records=cases,
        scales=scales,
        points_sha256=digest(folder / "points.npz"),
        method="density-fitted RKS PBE0",
        basis={"default": "def2-tzvpd", "I": "dzvp"},
        grid_level=4,
        origin="geometric centre",
        spin=0,
    )
    file = folder / "panel.json"
    file.write_text(json.dumps(panel, separators=(",", ":"), allow_nan=False))
    print(
        len(cases),
        sum(r["symmetry"] >= LIMIT for r in rows),
        sum(len(y) for y in mesh.values()),
        digest(selection),
        digest(file),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "geometry", "ensemble"):
        p.add_argument(k, type=Path)
    build(p.parse_args())
