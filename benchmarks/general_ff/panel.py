"""Freeze a new scaffold-disjoint, charge-balanced QM panel before training."""

from __future__ import annotations

import argparse
import csv
import json
from copy import copy
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import chemistry
import qm_geometry
import scaffold_audit
import scaffold_registry as registry
from chemistry import features, group_key, mapped_mol
from mbis import MbisRecord
from packed import sha
from reference import points


def eligible(mol):
    """Require a supported small molecule in one of the three charge classes."""
    return (
        8 <= mol.n_atoms <= 18
        and mol.n_heavy_atoms <= 10
        and abs(chemistry.net_charge(mol)) <= 1
        and mol.atomic_numbers().max() <= 17
    )


def rotate(mol, x):
    conjugated = mp.perceive.perceive_conjugated_bonds(mol)
    heavy = mol.topology().neighbor_counts(mol.atomic_numbers() > 1)
    rotated = copy(mol)
    for axis in mp.perceive.perceive_rotatable_bonds(mol):
        a, b = axis.j, axis.k
        if conjugated[mol.bond_between(a, b).row]:
            continue
        if min(a["atomic_number"], b["atomic_number"]) == 1:
            continue
        if min(heavy[a.row], heavy[b.row]) < 2:
            continue
        i, j = a.row, b.row
        side = [atom.row for atom in axis.downstream]
        far = sorted(set(range(len(x))) - set(side))
        for angle in (60, -60, 120, -120):
            rotated.coords = np.asarray(x, dtype=float)
            mp.conformer.rotate_bond(rotated, i, j, np.deg2rad(angle))
            y = rotated.coords
            dist = mp.Box(mp.core.Cell.undefined()).pairwise_distances(y[side], y[far])
            if dist.min() > 1.15 and not qm_geometry.findings(mol, y):
                return dict(axis=[i, j], angle=angle, x=mp.op.center_points(y)[0].tolist())
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runtime", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--h5", type=Path)
    args = p.parse_args()
    census = args.runtime / "census/mbis-0"
    folder = args.run / "qm"
    folder.mkdir(exist_ok=True)
    frozen = folder / "panel.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    original = scaffold_audit.book(args.run / "split-check.json", scaffold_audit.FIRST)
    split = scaffold_audit.checked(args.run / "split.tsv", original["split"])
    source = scaffold_audit.checked(census / "index.csv", original["index"])
    known = registry.project({line.split()[1] for line in split.read_text().splitlines()})
    old = {
        group_key(mapped_mol(r["smiles"]))
        for r in json.loads((args.runtime / "general-ff-02-prototype/small.json").read_text())
    }
    num = {0: 0, -1: 0, 1: 0}
    turned = num.copy()
    panel = []
    failures = []
    with (
        source.open() as index,
        h5py.File(args.h5 or census / "mbis_0.h5", "r") as f,
    ):
        for step, row in enumerate(csv.DictReader(index)):
            smi = row["mapped_isomeric_smiles"]
            if step < 70000:
                continue
            try:
                mol = mapped_mol(smi)
            except ValueError:
                failures.append([row["uuid"], "graph"])
                continue
            if not eligible(mol):
                continue
            q = chemistry.net_charge(mol)
            if num[q] == 18:
                continue
            key = group_key(mol)
            if registry.partition(key, known, old) != "new_held":
                continue
            z = mol.atomic_numbers()
            g = f[row["uuid"]]
            density = MbisRecord(g, smi, z, q)
            x = density.x
            issues = qm_geometry.findings(mol, x)
            if issues:
                failures.append([row["uuid"], "geometry", issues])
                continue
            alt = rotate(mol, x) if turned[q] < 3 else None
            if num[q] >= 15 + turned[q] and alt is None:
                continue
            panel.append(
                dict(
                    uid=row["uuid"],
                    group=key,
                    smiles=smi,
                    z=z.tolist(),
                    x=x.tolist(),
                    net=q,
                    graph={k: v.tolist() for k, v in features(mol).items()},
                    alt=alt,
                    reference=density.reference(),
                )
            )
            known.add(key)
            num[q] += 1
            turned[q] += int(alt is not None)
            print(step, num, turned, len(z), row["uuid"], flush=True)
            if sum(num.values()) == 54:
                break
    if sum(num.values()) != 54:
        raise ValueError(num)
    grids = {}
    for m in panel:
        for kind in ["base", "alt"]:
            if kind == "alt" and not m["alt"]:
                continue
            x = np.array(m["x"] if kind == "base" else m["alt"]["x"])
            for scale in (1.0, 1.2, 1.6, 2.0):
                name = f"{m['uid']}_{kind}_{scale}"
                grids[name] = points(m["z"], x, (scale,), count=80, phase=0.31)
    np.savez(folder / "points.npz", **grids)
    spec = dict(
        records=panel,
        method="density-fitted RKS PBE0/def2-TZVPD",
        grid_level=4,
        spin=0,
        scales=[1.0, 1.2, 1.6, 2.0],
        origin="geometric centre",
        molpy=mp.__version__,
        extension=sha(Path(mp._core.__file__)),
        geometry_sha256=sha(Path(qm_geometry.__file__)),
        selector_sha256=sha(Path(__file__)),
        excluded=failures,
        scaffold_index=registry.INDEX,
        source_index=original["index"],
        selection=(
            "first 18 distinct held scaffolds per net charge after record 70000, "
            "last slots reserved for rotors"
        ),
        points_sha256=sha(folder / "points.npz"),
    )
    frozen.write_text(json.dumps(spec, allow_nan=False, separators=(",", ":")))
    (folder / "panel.sha256").write_text(sha(frozen) + "  panel.json\n")


if __name__ == "__main__":
    main()
