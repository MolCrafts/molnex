"""Prepare a new, charge-balanced panel for the fixed R1 terminal checkpoint."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
from challenge_panel import COVERAGE, DIAGNOSTIC, INVENTORY, PREVIOUS
from large_data import verified
from scale_panel import SCALES

import chemistry
import scaffold_registry as registry
from chemistry import features
from mbis import MbisRecord
from medium.medium_panel import CHALLENGE, candidate, stratum
from medium.validate_reference import PANELS
from packed import sha
from reference import points
from train import read_json, save_json

BANDS = {f"medium_{net}": 384 for net in (-1, 0, 1)}
COUNT = sum(BANDS.values())
FRESH = "f240742e53288bd99a2b446a8b28dea0929e05fd5ee5e2cfdcc0e26079844aea"
NINE = "2b2574765fc025a50fc4ade879981eec9fcb06d0b7e1025140eb989e658e880d"
REGISTER = "5729fd147863908005286bb22d9834a4312b56ea897dddfe70ed3642a01eddba"


def select(scale, route, challenge, medium, conditioned):
    inventory = read_json(verified(scale / "coverage", "manifest.json", COVERAGE))
    diag = read_json(verified(scale, "diagnostic.json", DIAGNOSTIC))
    blocked = {r[3] for r in diag["records"]}
    for base, stamp in ((route, PREVIOUS), (challenge, CHALLENGE), (medium, PANELS["primary"])):
        blocked.update(
            r["group"] for r in read_json(verified(base / "probes", "panel.json", stamp))["records"]
        )
    for root, digest in ((scale / "external", NINE), (conditioned / "probes", FRESH)):
        blocked.update(
            r["group"] for r in read_json(verified(root, "panel.json", digest))["records"]
        )
    pools = defaultdict(list)
    scanned = 0
    for i in range(8):
        part = verified(scale / "coverage", f"{i}.tsv.gz", inventory["parts"][str(i)])
        with gzip.open(part, "rt") as f:
            for row in f:
                scanned += 1
                uid, s, key, q, n, e, tag, old = row.split()
                if int(old) or tag == "historic":
                    blocked.add(key)
                    continue
                q, n, e = int(q), int(n), int(e)
                if key in blocked:
                    continue
                band = stratum(q, n)
                if band in BANDS:
                    code = hashlib.sha256(f"general-ff-22|{band}|{uid}".encode()).digest()
                    pools[band].append((code, uid, s, key, q, n, e, i, tag))
    if scanned != 643430:
        raise ValueError(scanned)
    blocked = registry.project(blocked)
    assigned = set()
    rows = []
    for band, size in BANDS.items():
        selected = 0
        for _, uid, s, key, q, n, e, i, tag in sorted(pools[band]):
            native = registry.eligible(key, registry.HELD)
            if native is None or native in blocked or native in assigned:
                continue
            mol = candidate(s, q, n, e, band)
            if mol is None:
                continue
            z = chemistry.numbers(mol)
            if not registry.matches(mol, key) or int(key[:8], 16) / 2**32 < 0.8 or (sum(z) - q) % 2:
                raise ValueError((uid, band, key))
            assigned.add(native)
            rows.append(
                dict(
                    uid=uid,
                    smiles=s,
                    group=key,
                    net=q,
                    shard=i,
                    tag=tag,
                    band=band,
                    z=z,
                    graph={k: v.tolist() for k, v in features(mol).items()},
                )
            )
            selected += 1
            if selected == size:
                break
        if selected != size:
            raise ValueError((band, selected))
    if len(assigned) != COUNT or assigned & blocked:
        raise ValueError("Scaffold overlap")
    print(Counter(r["band"] for r in rows), Counter(r["shard"] for r in rows), flush=True)
    return dict(
        records=rows,
        program=sha(Path(__file__)),
        acceptance=REGISTER,
        extra=[NINE, FRESH],
        coverage=COVERAGE,
        diagnostic=DIAGNOSTIC,
        challenge=CHALLENGE,
        medium=PANELS["primary"],
        strata=sha(Path(__file__).parents[1] / "medium/medium_panel.py"),
        route=PREVIOUS,
        inventory=INVENTORY,
        molpy=mp.__version__,
        scanned=scanned,
        excluded=len(blocked),
        overlap=len(assigned & blocked),
    )


def prepare(root, scale, route, challenge, medium, conditioned, source):
    verified(root / "evidence", "acceptance.md", REGISTER)
    dst = root / "independent"
    dst.mkdir(parents=True, exist_ok=True)
    file = dst / "panel.json"
    if file.exists():
        raise FileExistsError(file)
    selection = dst / "selection.json"
    if not selection.exists():
        save_json(select(scale, route, challenge, medium, conditioned), selection)
        (dst / "selection.sha256").write_text(sha(selection) + "  selection.json\n")
    book = read_json(
        verified(dst, "selection.json", (dst / "selection.sha256").read_text().split()[0])
    )
    if book["program"] != sha(Path(__file__)):
        raise ValueError("Changed selection")
    if (
        len(book["records"]) != COUNT
        or book["overlap"]
        or book["acceptance"] != REGISTER
        or Counter(v["band"] for v in book["records"]) != BANDS
        or len({v["group"] for v in book["records"]}) != COUNT
    ):
        raise ValueError("Unregistered independent molecule selection")
    files = read_json(verified(scale / "source", "inventory.json", INVENTORY))["shards"]
    grids = {}
    for i, entry in enumerate(files):
        batch = [v for v in book["records"] if v["shard"] == i]
        if not batch:
            continue
        path = verified(source / f"mbis-{i}", entry["hdf5"], entry["hdf5_sha256"])
        with h5py.File(path) as f:
            for v in batch:
                uid = v["uid"]
                record = f[uid]
                density = MbisRecord(record, v["smiles"], v["z"], v["net"])
                x = density.x
                v.update(x=x.tolist(), alt=None, reference=density.reference())
                for s in SCALES:
                    grids[f"{uid}_base_{s}"] = points(v["z"], x, (s,), count=80, phase=0.31)
        print("verified", i, len(batch), flush=True)
    if len(grids) != COUNT * len(SCALES):
        raise ValueError("Missing probes")
    np.savez(dst / "points.npz", **grids)
    panel = dict(
        records=book["records"],
        selection=sha(selection),
        points_sha256=sha(dst / "points.npz"),
        scales=SCALES,
        acceptance=REGISTER,
        origin="geometric centre",
        grid_level=4,
        spin=0,
        method="density-fitted RKS PBE0",
        basis={"default": "def2-tzvpd", "I": "dzvp"},
    )
    file.write_text(json.dumps(panel, allow_nan=False, separators=(",", ":")))
    (dst / "panel.sha256").write_text(sha(file) + "  panel.json\n")
    print(sha(selection), sha(file), len(book["records"]), len(grids))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("root", "scale", "route", "challenge", "medium", "conditioned", "source"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    prepare(
        args.root,
        args.scale,
        args.route,
        args.challenge,
        args.medium,
        args.conditioned,
        args.source,
    )
