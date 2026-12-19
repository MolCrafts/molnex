"""Prepare the original THEMol conformers of the 64 ions after primary scoring.

This is a paired diagnostic. It cannot introduce, remove or replace any graph.
The first shard is used only to identify comparison cohorts in the existing
held-out scores. The second shard supplies the 64 extra conformers.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import chemistry
import ion_panel
import qm_geometry
import scaffold_registry as registry
from chemistry import features, mapped_mol
from ion_held import aggregate
from ion_model import ION_PANEL
from mbis import MbisRecord
from packed import sha
from reference import points
from train import read_json, save_json

SHARD = "d2a6b469fec5730626230244c98c56f28c77777d8932e8093837e8947a623452"
INDEX = "dc8263bb2832874d4ef27dd24b1e750e08ffe6cbaf985539fbbd85761329916d"


def matched(root, h5):
    report = read_json(root / "ion_held.json")
    path = root / "ion_held.jsonl.gz"
    if (
        sha(path) != report["records"]
        or sha(h5) != read_json(root / "cache/manifest.json")["source"]["hdf5_sha256"]
    ):
        raise ValueError("Wrong MBIS comparison set")
    subsets = {"matched": [], "other": []}
    with h5py.File(h5) as source, gzip.open(path, "rt") as stream:
        for r in map(json.loads, stream):
            if r["split"] != "new_held":
                continue
            raw = source[r["uid"]]
            mol = mapped_mol(raw["mapped_isomeric_smiles"].asstr()[()])
            if (
                mol.n_atoms != r["n"]
                or chemistry.net_charge(mol) != r["net"]
                or not np.array_equal(mol.atomic_numbers(), raw["atomic_numbers"][:, 0])
                or not registry.matches(mol, r["group"])
            ):
                raise ValueError(f"Identity mismatch for {r['uid']}")
            subsets["matched" if ion_panel.eligible(mol) else "other"].append(r)
    if [len(r) for r in subsets.values()] != [2142, 3054]:
        raise ValueError("Wrong cohort size")
    out = {k: aggregate(v) for k, v in subsets.items()}
    out.update(
        columns=report["columns"],
        models=report["models"],
        source=report["records"],
        molpy=mp.__version__,
        extension=sha(Path(mp._core.__file__)),
        selector_sha256=sha(Path(__file__)),
        ion_selector_sha256=sha(Path(ion_panel.__file__)),
        selected=[r["uid"] for r in subsets["matched"]],
        scope="Size, charge and element filters only. Within-group composition can differ.",
    )
    save_json(out, root / "matched.json")
    for k in subsets:
        print(k, out[k]["all"]["b6_minus_b5x"]["body"])


def matches_graph(mol, previous):
    """Compare frozen edge features at the same mapped endpoints in either order."""
    current = features(mol)
    if current.keys() != previous.keys() or any(
        current[key].tolist() != previous[key] for key in ("node", "formal", "equivalent")
    ):
        return False
    atoms = mol.atoms
    rows = []
    for i, j in previous["pairs"]:
        if min(i, j) < 0 or max(i, j) >= mol.n_atoms:
            return False
        bond = mol.bond_between(atoms[i], atoms[j])
        if bond is None:
            return False
        rows.append(bond.row)
    if sorted(rows) != list(range(mol.n_bonds)):
        return False
    return current["edge"][rows].tolist() == previous["edge"]


def prepare(root, index, h5):
    original = root / "ion_qm/panel.json"
    if sha(original) != ION_PANEL or sha(h5) != SHARD or sha(index) != INDEX:
        raise ValueError("Wrong parent or source")
    primary = read_json(root / "ion_report.json")
    parent = read_json(original)
    ids = {r["uid"] for r in parent["records"]}
    if len(ids) != 64 or ids != set(primary["references"]) or primary["panel"] != ION_PANEL:
        raise ValueError("Incomplete original evaluation")
    with index.open() as f:
        chosen = [r for r in csv.DictReader(f) if r["uuid"] in ids]
    smiles = {r["uuid"]: r["mapped_isomeric_smiles"] for r in chosen}
    if len(chosen) != 64 or ids != set(smiles) or any(r["h5_file"] != "mbis_1.h5" for r in chosen):
        raise ValueError("Inconsistent source index")
    folder = root / "transfer_qm"
    panel = folder / "panel.json"
    if panel.exists():
        raise FileExistsError(panel)
    records = []
    grids = {}
    flagged = {}
    with h5py.File(h5) as source:
        for prev in parent["records"]:
            uid = prev["uid"]
            raw = source[uid]
            mol = mapped_mol(smiles[uid])
            z = raw["atomic_numbers"][:, 0].astype(int)
            if (
                prev["smiles"] != smiles[uid]
                or not registry.matches(mol, prev["group"])
                or chemistry.net_charge(mol) != prev["net"]
                or z.tolist() != prev["z"]
                or chemistry.numbers(mol) != prev["z"]
                or not matches_graph(mol, prev["graph"])
            ):
                raise ValueError(f"Identity mismatch for {uid}")
            density = MbisRecord(raw, prev["smiles"], prev["z"], prev["net"])
            x = density.x
            # Paired records are frozen. Report every finding without replacing a graph.
            issues = qm_geometry.findings(mol, x)
            if issues:
                flagged[uid] = issues
            records.append(
                dict(
                    **{k: prev[k] for k in ("uid", "group", "z", "smiles", "graph", "net")},
                    x=x.tolist(),
                    alt=None,
                    reference=density.reference(),
                )
            )
            for s in parent["scales"]:
                grids[f"{uid}_base_{s}"] = points(z, x, (s,), count=80, phase=0.31)
    folder.mkdir(exist_ok=True)
    np.savez(folder / "points.npz", **grids)
    data = dict(
        **{k: parent[k] for k in ("scales", "method", "spin", "grid_level", "origin")},
        parent=ION_PANEL,
        records=records,
        source=SHARD,
        index=INDEX,
        molpy=mp.__version__,
        extension=sha(Path(mp._core.__file__)),
        geometry_sha256=sha(Path(qm_geometry.__file__)),
        geometry_findings=flagged,
        selector_sha256=sha(Path(__file__)),
        points_sha256=sha(folder / "points.npz"),
        geometry="THEMol mbis_1.h5, same graph and atom map as the independent ion panel",
    )
    panel.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    (folder / "panel.sha256").write_text(sha(panel) + "  panel.json\n")
    print(sha(panel), len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    subs = parser.add_subparsers(dest="action", required=True)
    first = subs.add_parser("match")
    first.add_argument("h5", type=Path)
    second = subs.add_parser("conformers")
    second.add_argument("index", type=Path)
    second.add_argument("h5", type=Path)
    a = parser.parse_args()
    if a.action == "match":
        matched(a.root, a.h5)
    else:
        prepare(a.root, a.index, a.h5)
