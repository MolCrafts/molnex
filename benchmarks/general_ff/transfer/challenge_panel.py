"""Freeze 160 challenge graphs from the scale experiment without model rankings."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
from large_data import verified
from scale_panel import SCALES

import chemistry
import scaffold_registry as registry
from chemistry import features, mapped_mol
from mbis import MbisRecord
from packed import sha
from reference import ELEMENTS, points
from train import read_json, save_json

COVERAGE = "5c5a9b7071fafb77b248a5d1ffe8c6f0dda03a3bfb7a6da6c61581255f77c8a4"
DIAGNOSTIC = "7c3a603476a91c67b87c55c63e6371667caccd77475050b790d10196b9dce268"
PREVIOUS = "2b0b2f50fce8c169e3ccd14c06a051ef6cae8ceb90fafc4e5f620bbfd28437f0"
INVENTORY = "27b5cf63d5e32db415d8254d05c24ec23c204c2fc4f9f138b4964d8482b685ae"
RARE = {"I": 53, "Br": 35, "B": 5, "P": 15, "Si": 14}
LARGE = {0: "large_neutral", 1: "large_positive", -1: "large_negative"}
MULTI = {2: "cation2", -2: "anion2"}
BANDS = (*RARE, *LARGE.values(), *MULTI.values())
EACH = 16


def strata(i, tag, q, z):
    n = len(z)
    h = n - z.count(1)
    if i >= 4 and tag == "absent_from_0":
        if q == 0 and 8 <= n <= 34 and 5 <= h <= 16:
            for name, element in RARE.items():
                if element in z:
                    yield name
        if q in LARGE and 35 <= n <= 50 and 17 <= h <= 22:
            yield LARGE[q]
    if q in MULTI and tag != "historic" and 8 <= n <= 50 and 6 <= h <= 23:
        yield MULTI[q]


def draw(pools, blocked, *, identity=str):
    assigned = set()
    for band in BANDS:
        count = 0
        for u in sorted(
            pools[band],
            key=lambda uid: hashlib.sha256(("general-ff-13|" + band + "|" + uid).encode()).digest(),
        ):
            item = pools[band][u]
            key = identity(item["group"])
            if key is None or key in blocked or key in assigned:
                continue
            assigned.add(key)
            yield dict(band=band, **item)
            count += 1
            if count == EACH:
                break
        if count != EACH:
            raise ValueError("Insufficient distinct scaffolds for " + band)


def select(scale, route):
    files = read_json(verified(scale / "coverage", "manifest.json", COVERAGE))
    other = read_json(verified(scale, "diagnostic.json", DIAGNOSTIC))["records"]
    before = read_json(verified(route / "probes", "panel.json", PREVIOUS))["records"]
    blocked = {x[3] for x in other} | {x["group"] for x in before}
    pools = defaultdict(dict)
    count = 0
    for i in range(8):
        part = verified(scale / "coverage", f"{i}.tsv.gz", files["parts"][str(i)])
        with gzip.open(part, "rt") as f:
            for row in f:
                count += 1
                uid, s, key, q, n, e, tag, old = row.split()
                if tag == "historic" or int(old):
                    blocked.add(key)
                    continue
                q, n, e = int(q), int(n), int(e)
                if not (8 <= n <= 50) or (q not in MULTI and (i < 4 or tag != "absent_from_0")):
                    continue
                if key in blocked:
                    continue
                mol = mapped_mol(s)
                z = [a["atomic_number"] for a in mol.atoms]
                if (len(z), mol.n_bonds, chemistry.net_charge(mol)) != (n, e, q):
                    raise ValueError(f"Unexpected graph {uid}")
                for band in strata(i, tag, q, z):
                    pools[band][uid] = dict(
                        uid=uid, smiles=s, net=q, group=key, shard=i, z=z, tag=tag
                    )
    if count != 643430:
        raise ValueError("Incomplete coverage collection")
    records = list(
        draw(
            pools,
            registry.project(blocked),
            identity=lambda k: registry.eligible(k, registry.HELD),
        )
    )
    for r in records:
        mol = mapped_mol(r["smiles"])
        if (
            not registry.matches(mol, r["group"])
            or int(r["group"][:8], 16) / 2**32 < 0.8
            or (sum(r["z"]) - r["net"]) % 2
        ):
            raise ValueError("Wrong graph split or spin")
        r["graph"] = {k: v.tolist() for k, v in features(mol).items()}
    if set(ELEMENTS) != {z for r in records for z in r["z"]}:
        raise ValueError("The challenge set is missing an element")
    return dict(
        coverage=COVERAGE,
        previous=PREVIOUS,
        diagnostic=DIAGNOSTIC,
        inventory=INVENTORY,
        molpy=mp.__version__,
        records=records,
        code=sha(Path(__file__)),
    )


def prepare(root, scale, route, source):
    dst = root / "probes"
    dst.mkdir(parents=True, exist_ok=True)
    selection = dst / "selection.json"
    if (dst / "panel.json").exists():
        raise FileExistsError("The challenge panel has already been frozen")
    if not selection.exists():
        save_json(select(scale, route), selection)
        (dst / "selection.sha256").write_text(sha(selection) + "  selection.json\n")
    book = read_json(
        verified(dst, "selection.json", (dst / "selection.sha256").read_text().split()[0])
    )
    if book["code"] != sha(Path(__file__)):
        raise ValueError("Unexpected selection program")
    files = read_json(verified(scale / "source", "inventory.json", INVENTORY))["shards"]
    grids = {}
    for i, entry in enumerate(files):
        rows = [r for r in book["records"] if r["shard"] == i]
        if not rows:
            continue
        h5 = verified(source / f"mbis-{i}", entry["hdf5"], entry["hdf5_sha256"])
        with h5py.File(h5) as f:
            for r in rows:
                uid = r["uid"]
                raw = f[uid]
                density = MbisRecord(raw, r["smiles"], r["z"], r["net"])
                x = density.x
                r.update(x=x.tolist(), alt=None, reference=density.reference())
                for s in SCALES:
                    grids[f"{uid}_base_{s}"] = points(r["z"], x, (s,), count=80, phase=0.31)
        print("read", i, len(rows), flush=True)
    if len(grids) != len(BANDS) * EACH * len(SCALES):
        raise ValueError("Incomplete challenge panel")
    np.savez(dst / "points.npz", **grids)
    panel = dict(
        records=book["records"],
        selection=sha(selection),
        points_sha256=sha(dst / "points.npz"),
        scales=SCALES,
        origin="geometric centre",
        grid_level=4,
        spin=0,
        method="density-fitted RKS PBE0",
        basis={"default": "def2-tzvpd", "I": "dzvp"},
    )
    file = dst / "panel.json"
    file.write_text(json.dumps(panel, allow_nan=False, separators=(",", ":")))
    (dst / "panel.sha256").write_text(sha(file) + "  panel.json\n")
    print(sha(selection), sha(file), len(book["records"]), len(grids))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("root", "scale", "route", "source"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    prepare(args.root, args.scale, args.route, args.source)
