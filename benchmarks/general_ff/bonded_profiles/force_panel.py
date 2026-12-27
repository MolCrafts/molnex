"""Two non-overlapping energy and gradient panels, selected from chemistry and coordinates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
import scaffold_spice
from bonded_profiles import balanced_assess, balanced_panel, census, force_training, scans
from chemistry import group_key, mapped_mol
from conformers import pack
from deformation import roster
from field_response.common import digest, read, require, save

HISTORY = "cd2294daa1247f1e4ecf741f3589344c832e5490bd8f9fd2d3db9fe88f0bbc26"
CAP = 2048


def order(uid):
    return hashlib.sha256(("156|" + uid).encode()).digest()


def spice(root):
    src = root / "records/population.npz"
    meta = read(src.with_suffix(".json"), HISTORY)
    require(
        meta["arrays"] == digest(src)
        and registry.original(meta)
        and meta["source"] == pack.SOURCE
        and meta["partition"] == registry.SPICE_PROGRAM,
        "Changed SPICE coordinate source",
    )
    with np.load(src, allow_pickle=False) as arrays:
        coords = arrays["coords"]
    for row in sorted((r for r in meta["graphs"] if r["primary"]), key=lambda r: order(r["uid"])):
        require(row["split"] == "historical", "Wrong history")
        mol = mapped_mol(row["smiles"])
        require(
            registry.matches(mol, row["group"])
            and [a["atomic_number"] for a in mol.atoms] == row["z"],
            "SPICE roles",
        )
        minimal = {k: row[k] for k in ("uid", "group", "frames", "z", "smiles", "bonds")}
        m, n = len(row["z"]), row["frames"]
        offset = row["offset"]
        minimal["coordinates"] = hashlib.sha256(
            np.ascontiguousarray(coords[offset : offset + m * n], dtype="<f8").tobytes()
        ).hexdigest()
        yield minimal, mol, coords[offset : offset + m * n].reshape(n, m, 3), census.domain(mol)


def torsion(a):
    src, idx = scans.FILES[46]
    require(digest(a.index) == idx and digest(a.source) == src, "Wrong scan source")
    with a.index.open() as f:
        collection = list(csv.DictReader(f))
    n = len(collection)
    skip = {i * (n // 128) for i in range(128)} | {int(i * (n - 1) / 127) for i in range(128)}
    records = [record for i, record in enumerate(collection) if i not in skip]
    with h5py.File(a.source, "r", rdcc_nbytes=32 * 1024**2) as file:
        for item in sorted(records, key=lambda r: order(r["uuid"])):
            m = int(item["num_constraints"])
            fail, mol = balanced_panel.graph(item)
            if m < 6 or fail:
                yield None, None, None, ("few_frames" if m < 6 else fail)
                continue
            axis = json.loads(item["torsion_indices"])
            require(
                len(axis) == len(set(axis)) == 4
                and all(
                    mol.bond_between(mol.atoms[i], mol.atoms[j]) is not None
                    for i, j in zip(axis, axis[1:], strict=False)
                ),
                "Bad axis",
            )
            row = dict(
                uid=item["uuid"],
                smiles=item["mapped_isomeric_smiles"],
                frames=m,
                group=group_key(mol),
                z=[atom["atomic_number"] for atom in mol.atoms],
                axis=axis,
                bonds=[[b.itom.row, b.jtom.row] for b in mol.bonds],
            )
            yield row, mol, file, None


def choose(source, occupied, mode):
    skipped = Counter()
    seen = set()
    selected = []
    try:
        for i, (row, mol, src, fail) in enumerate(source, 1):
            if fail:
                skipped[fail] += 1
                continue
            group = group_key(mol)
            if group in occupied or group in seen:
                skipped["duplicate" if group in seen else "excluded"] += 1
                continue
            if mode == "spice":
                require(
                    roster.registered_partition(row["group"]) == "historical",
                    "Unregistered SPICE split",
                )
                ok = scaffold_spice.partition(group) == "historical" and registry.allowed(
                    group, registry.HELD
                )
            else:
                ok = scans.partition(group) == "confirmation"
            if not ok:
                skipped["outside"] += 1
                continue
            xyz = scans.coordinates(src[row["uid"]], row) if mode == "scan" else src
            reason = scans.screen(mol, xyz, row["z"], row["bonds"])
            if reason:
                skipped[reason] += 1
                continue
            seen.add(group)
            if mode == "spice":
                row = dict(row, historical_group=row["group"], group=group)
            selected.append(row)
            if not len(seen) % 512:
                print(mode, i, len(seen), flush=True)
            if len(seen) == CAP:
                break
    finally:
        source.close()
    require(
        len(seen) == len({r["uid"] for r in selected}) == len(selected) > 0
        and sum(skipped.values()) + len(selected) == i
        and not seen & occupied,
        "Roster overlap",
    )
    counts = dict(
        considered=i,
        skipped=dict(skipped),
        graphs=len(seen),
        frames=sum(r["frames"] for r in selected),
        occupied=len(occupied),
    )
    occupied.update(seen)
    return dict(counts=counts, rows=selected)


def build(a):
    require(digest(a.experiment / "evidence/spec.md") == force_training.PLAN, "Unexpected protocol")
    occupied = balanced_panel.exclusion(a)
    held = read(a.pilot / "records/fresh-panel.json", balanced_assess.FRESH)
    occupied.update(registry.native(r["group"]) for r in held["rows"])
    pub = choose(spice(a.history), occupied, "spice")
    scan = choose(torsion(a), occupied, "scan")
    proof = dict(
        program=digest(__file__),
        plan=force_training.PLAN,
        molpy=mp.__version__,
        scans=digest(scans.__file__),
        exclusion=digest(balanced_panel.__file__),
        prior=balanced_assess.FRESH,
        history=HISTORY,
        spice=pack.SOURCE,
        scan=scans.FILES[46][0],
    )
    print(pub["counts"], scan["counts"])
    print(save(a.experiment / "records/fresh-panel.json", dict(proof=proof, spice=pub, scan=scan)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "experiment",
        "pilot",
        "history",
        "population",
        "panel",
        "spice",
        "scan",
        "source",
        "index",
    ):
        cli.add_argument(name, type=Path)
    build(cli.parse_args())
