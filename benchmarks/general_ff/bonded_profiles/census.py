"""Freeze the #140 domain using graphs and coordinates only. No energy or force is read."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
from bonded_profiles.graph import domain
from chemistry import mapped_mol, nonlinear_angles
from conformers import pack
from deformation import dataset, roster
from field_response.common import digest, read, require, save

SPEC = "18863eb054f0abce411ad028055d89b703b58349dc6d99450b4b25808952ad1c"
ROSTER = "db4f4519c75200d5746378a138859c3fb8b6d39a97b3f9513a3231bc8ef8c7b4"
SPLITS = ("fit", "dev", "confirmation")


def coordinates(g, row):
    n, m = row["frames"], len(row["z"])
    require(
        g["smiles"].asstr()[0] == row["smiles"]
        and g["subset"].asstr()[0].startswith("SPICE PubChem "),
        "Changed SPICE graph",
    )
    np.testing.assert_array_equal(g["atomic_numbers"][:], row["z"])
    x = pack.field(g, "conformations", (n, m, 3), "bohr")
    return (mp.op.center_points(x)[0]) * pack.BOHR


def geometry(mol, g, row):
    x = coordinates(g, row)
    if dataset.screen(row["z"], row["bonds"], x)["frames"]:
        return "covalent_screen"
    angles = nonlinear_angles(mol)
    if angles:
        sine, _ = mp.Box(mp.core.Cell.undefined()).bond_angle_components(x, angles)
        if np.any(sine < 0.04):
            return "nearly_linear_bend"
    return None


def census(root, roster_path, source):
    require(digest(root / "evidence/spec.md") == SPEC and digest(source) == pack.SOURCE, "Inputs")
    manifest = read(roster_path, ROSTER)
    require(
        registry.original(manifest) and manifest["source"] == pack.SOURCE,
        "Different signed SPICE roster",
    )
    rows = manifest["calibration"] + manifest["confirmation"]
    require(
        len(rows) == len({r["group"] for r in rows}) == len({r["uid"] for r in rows}),
        "Overlapping scaffolds",
    )
    ledger = {k: [] for k in SPLITS}
    rejected = []
    stats = Counter()
    with h5py.File(source, "r") as f:
        for index, row in enumerate(rows):
            pool = row["pool"].split("_")[-1]
            require(
                pool in ledger
                and roster.registered_partition(row["group"]) == row["split"] != "historical",
                "Holdout mismatch",
            )
            if not index % 1000:
                print(index, stats, flush=True)
            reason = "ion" if row["net"] else None
            if reason is None:
                mol = mapped_mol(row["smiles"])
                require(
                    registry.matches(mol, row["group"])
                    and [a["atomic_number"] for a in mol.atoms] == row["z"]
                    and sorted(sorted([b.itom.row, b.jtom.row]) for b in mol.bonds)
                    == sorted(sorted(b) for b in row["bonds"]),
                    "Graph mapping mismatch",
                )
                reason = domain(mol) or geometry(mol, f[row["uid"]], row)
            if reason:
                rejected.append(dict(uid=row["uid"], group=row["group"], split=pool, reason=reason))
                stats[reason] += 1
            else:
                ledger[pool].append(row)
                stats[pool] += 1
    require(sum(stats.values()) == len(rows), "Incomplete scan")
    frames = {k: sum(r["frames"] for r in v) for k, v in ledger.items()}
    elements = {
        k: dict(sorted(Counter(t for r in v for t in r["z"]).items())) for k, v in ledger.items()
    }
    print(stats, frames, elements)
    print(
        save(
            root / "records/census.json",
            dict(
                spec=SPEC,
                roster=ROSTER,
                source=pack.SOURCE,
                molpy=mp.__version__,
                program=digest(__file__),
                screen=digest(dataset.__file__),
                counts=stats,
                frames=frames,
                elements=elements,
                records=ledger,
                rejected=rejected,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "roster", "source"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    census(a.root, a.roster, a.source)
