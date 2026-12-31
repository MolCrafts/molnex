"""Freeze a larger, singly charged panel, disjoint from the entire first HDF5 shard."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
import qm_geometry
import scaffold_registry as registry
from chemistry import features, group_key, mapped_mol
from extend_density import CENSUS
from packed import sha
from reference import points
from train import SPLIT

INDEX = "4c2860ade232376170aef1801bd6c834bce32e6946fa0e71da9d044506fa9490"


def eligible(mol):
    """Use the same graph criteria for fresh ions and the paired MBIS subset."""
    return (
        19 <= mol.n_atoms <= 34
        and 11 <= mol.n_heavy_atoms <= 16
        and abs(chemistry.net_charge(mol)) == 1
        and mol.atomic_numbers().max() <= 17
    )


def prepare(root, index):
    census = root / "extension/census.tsv"
    if sha(root / "split.tsv") != SPLIT or sha(census) != CENSUS or sha(index) != INDEX:
        raise ValueError("Changed data universe")
    known = set()
    names = set()
    for p in [root / "split.tsv", census]:
        with p.open() as f:
            for record in f:
                uid, scaffold, *_ = record.split()
                known.add(scaffold)
                names.add(uid)
    if len(names) != 430906:
        raise ValueError("Wrong reference cohort")
    known = registry.project(known)
    folder = root / "ion_qm"
    folder.mkdir(exist_ok=True)
    panel = folder / "panel.json"
    if panel.exists():
        raise FileExistsError(panel)
    molecules = []
    count = {-1: 0, 1: 0}
    failures = []
    with index.open() as f:
        for row in csv.DictReader(f):
            if row["h5_file"] != "mbis_1.h5":
                continue
            smiles = row["mapped_isomeric_smiles"]
            try:
                mol = mapped_mol(smiles)
            except ValueError:
                failures.append([row["uuid"], "graph"])
                continue
            if not eligible(mol):
                continue
            net = chemistry.net_charge(mol)
            if count[net] >= 32:
                continue
            key = group_key(mol)
            if row["uuid"] in names or registry.partition(key, known, ()) != "new_held":
                continue
            graph = {k: v.tolist() for k, v in features(mol).items()}
            try:
                chemistry.relax(mol, 137)
            except chemistry.TypingError:
                failures.append([row["uuid"], "missing-MMFF"])
                continue
            except (chemistry.EmbeddingError, chemistry.RelaxationError):
                failures.append([row["uuid"], "geometry"])
                continue
            x = mol.coords
            x, _ = mp.op.center_points(x)
            issues = qm_geometry.findings(mol, x)
            if issues:
                failures.append([row["uuid"], "geometry", issues])
                continue
            molecules.append(
                dict(
                    uid=row["uuid"],
                    net=net,
                    group=key,
                    smiles=smiles,
                    z=chemistry.numbers(mol),
                    mmff=dict(x=x.tolist()),
                    graph=graph,
                )
            )
            known.add(key)
            count[net] += 1
            if len(molecules) == 64:
                break
    if len(molecules) != 64:
        raise ValueError(count)
    scales = [1.0, 1.2, 1.6, 2.0]
    grids = {
        f"{m['uid']}_mmff_{s}": points(m["z"], np.array(m["mmff"]["x"]), (s,), count=80, phase=0.31)
        for m in molecules
        for s in scales
    }
    np.savez(folder / "points.npz", **grids)
    spec = dict(
        records=molecules,
        grid_level=4,
        spin=0,
        origin="geometric centre",
        source_index=INDEX,
        shard="mbis_1.h5",
        census=CENSUS,
        scales=scales,
        molpy=mp.__version__,
        extension=sha(Path(mp._core.__file__)),
        geometry_sha256=sha(Path(qm_geometry.__file__)),
        excluded=failures,
        method="density-fitted RKS PBE0/def2-TZVPD",
        geometry="MolPy Conformer seed 137 and MMFF94s",
        scaffold_index=registry.INDEX,
        points_sha256=sha(folder / "points.npz"),
        selector_sha256=sha(Path(__file__)),
    )
    panel.write_text(json.dumps(spec, allow_nan=False, separators=(",", ":")))
    (folder / "panel.sha256").write_text(sha(panel) + "  panel.json\n")
    print(sha(panel), count, "failed before selection", len(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.index)
