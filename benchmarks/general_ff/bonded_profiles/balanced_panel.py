"""Enroll a fresh THEMol comparison panel. Read identities and coordinates only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp

import scaffold_registry as registry
from bonded_profiles import balanced, census, frozen, scan_design, scans, select_joint, targets
from chemistry import group_key, mapped_mol
from field_response.common import digest, read, require, save


def exclusion(a):
    universe = read(a.population, census.ROSTER)
    spice = read(a.spice / "records/census.json", targets.CENSUS)
    d = read(a.panel, scans.EXCLUDED)
    occupied = {r["group"] for k in ("calibration", "confirmation") for r in universe[k]}
    occupied.update(r["group"] for r in d["rows"])
    occupied.update(r["group"] for group in spice["records"].values() for r in group)
    for side, key in ((42, scan_design.SAMPLES), (46, select_joint.PANEL)):
        base = read(a.scan / "records" / f"scans-{side}.json", key)
        require(frozen.historical(base, "scans.py"), "Panel code changed")
        occupied.update(r["group"] for group in base["records"].values() for r in group)
    return registry.project(occupied)


def graph(item):
    try:
        mol = mapped_mol(item["mapped_isomeric_smiles"])
    except ValueError:
        return "invalid_graph", None
    return census.domain(mol), mol


def select(a):
    require(digest(a.experiment / "evidence/spec.md") == balanced.PLAN, "Selection changed")
    src, idx = scans.FILES[46]
    require(digest(a.source) == src and digest(a.index) == idx, "Changed THEMol inputs")
    occupied = exclusion(a)
    with a.index.open() as file:
        index = list(csv.DictReader(file))
    n = len(index)
    skip = {i * (n // 128) for i in range(128)} | {int(i * (n - 1) / 127) for i in range(128)}
    index = [row for i, row in enumerate(index) if i not in skip]
    index.sort(key=lambda r: hashlib.sha256(("152|" + r["uuid"]).encode()).digest())
    stats = Counter()
    selected = []
    seen = set()
    with h5py.File(a.source, "r", rdcc_nbytes=64 * 1024**2) as file:
        for i, item in enumerate(index):
            count = int(item["num_constraints"])
            if count < 6:
                stats["few_frames"] += 1
                continue
            failure, mol = graph(item)
            if failure:
                stats[failure] += 1
                continue
            group = group_key(mol)
            if group in seen or group in occupied:
                stats["duplicate" if group in seen else "excluded"] += 1
                continue
            if scans.partition(group) != "confirmation":
                stats["other_partition"] += 1
                continue
            z = [atom["atomic_number"] for atom in mol.atoms]
            axis = json.loads(item["torsion_indices"])
            bonds = [[b.itom.row, b.jtom.row] for b in mol.bonds]
            require(
                len(axis) == len(set(axis)) == 4
                and all(
                    mol.bond_between(mol.atoms[a], mol.atoms[b]) is not None
                    for a, b in zip(axis, axis[1:], strict=False)
                ),
                "Unexpected torsion",
            )
            row = dict(
                uid=item["uuid"],
                smiles=item["mapped_isomeric_smiles"],
                group=group,
                z=z,
                bonds=bonds,
                axis=axis,
                frames=count,
                split="fresh",
            )
            xyz = scans.coordinates(file[row["uid"]], row)
            failure = scans.screen(mol, xyz, z, bonds)
            if failure:
                stats[failure] += 1
                continue
            selected.append(row)
            seen.add(group)
            if not len(seen) % 256:
                print(i + 1, len(seen), flush=True)
            if len(seen) == 2048:
                break
    require(
        len(seen) == len({r["uid"] for r in selected}) == len(selected)
        and not (seen & occupied)
        and seen
        and (len(seen) == 2048 or i + 1 == len(index)),
        "Bad eligibility",
    )
    counts = dict(
        eligible=len(seen),
        frames=sum(r["frames"] for r in selected),
        skipped=dict(stats),
        occupied=len(occupied),
        old_indices=len(skip),
        considered=i + 1,
    )
    require(counts["eligible"] + sum(stats.values()) == counts["considered"], "Unaccounted rows")
    provenance = dict(
        program=digest(__file__),
        definitions=digest(scans.__file__),
        plan=balanced.PLAN,
        molpy=mp.__version__,
        source=src,
        index=idx,
        exclusions=[
            census.ROSTER,
            targets.CENSUS,
            scans.EXCLUDED,
            scan_design.SAMPLES,
            select_joint.PANEL,
        ],
    )
    print(
        counts,
        save(
            a.experiment / "records/fresh-panel.json",
            dict(provenance=provenance, counts=counts, rows=selected),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("experiment", "population", "panel", "spice", "scan", "source", "index"):
        cli.add_argument(k, type=Path)
    select(cli.parse_args())
