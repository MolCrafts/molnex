"""Pre-register disjoint scaffold samples without using ranks or model scores."""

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
from chemistry import features, mapped_mol
from mbis import MbisRecord
from packed import sha
from reference import points
from train import read_json, save_json

CHALLENGE = "4c37ae4df06d9a981feca89ffac76229b2b2aef1d3bb9d97d3c94ad72ed31f84"
BANDS = {
    **{f"{size}_{net}": 96 for size in ("small", "medium") for net in (-1, 0, 1)},
    **{f"large_{net}": 32 for net in (-1, 0, 1)},
    "double_-2": 32,
    "double_2": 32,
}


# Charge and atom count identify at most one possible band. Rank candidates
# in that band before parsing graphs, so rejected graphs consume no quota.
LIMITS = (
    ("small", (0, 1), (8, 18), (4, 10)),
    ("medium", (0, 1), (19, 34), (11, 16)),
    ("large", (0, 1), (35, 50), (17, 22)),
    ("double", (2,), (8, 34), (6, 16)),
)


def stratum(q, n, h=None):
    for size, charges, (a, b), (lo, hi) in LIMITS:
        if abs(q) in charges and a <= n <= b and (h is None or lo <= h <= hi):
            return f"{size}_{q}"
    return None


def candidate(smiles, q, n, edges, band):
    """Validate the signed row and count heavy atoms on its ordered MolPy graph."""
    mol = mapped_mol(smiles)
    if chemistry.net_charge(mol) != q or mol.n_atoms != n or mol.n_bonds != edges:
        raise ValueError("Molecular inventory disagrees with mapped SMILES")
    return mol if stratum(q, n, mol.n_heavy_atoms) == band else None


def select(scale, route, challenge):
    inventory = read_json(verified(scale / "coverage", "manifest.json", COVERAGE))
    diag = read_json(verified(scale, "diagnostic.json", DIAGNOSTIC))
    blocked = {r[3] for r in diag["records"]}
    for base, stamp in ((route, PREVIOUS), (challenge, CHALLENGE)):
        blocked.update(
            r["group"] for r in read_json(verified(base / "probes", "panel.json", stamp))["records"]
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
                    code = hashlib.sha256(f"general-ff-18|{band}|{uid}".encode()).digest()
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
    if len(assigned) != 736 or assigned & blocked:
        raise ValueError("Scaffold overlap")
    print(Counter(r["band"] for r in rows), Counter(r["shard"] for r in rows), flush=True)
    return dict(
        records=rows,
        program=sha(Path(__file__)),
        coverage=COVERAGE,
        diagnostic=DIAGNOSTIC,
        challenge=CHALLENGE,
        route=PREVIOUS,
        inventory=INVENTORY,
        molpy=mp.__version__,
        scanned=scanned,
        excluded=len(blocked),
        overlap=len(assigned & blocked),
    )


def prepare(root, scale, route, challenge, source):
    dst = root / "probes"
    dst.mkdir(parents=True, exist_ok=True)
    file = dst / "panel.json"
    if file.exists():
        raise FileExistsError(file)
    selection = dst / "selection.json"
    if not selection.exists():
        save_json(select(scale, route, challenge), selection)
        (dst / "selection.sha256").write_text(sha(selection) + "  selection.json\n")
    book = read_json(
        verified(dst, "selection.json", (dst / "selection.sha256").read_text().split()[0])
    )
    if book["program"] != sha(Path(__file__)):
        raise ValueError("Changed selection")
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
    if len(grids) != 736 * len(SCALES):
        raise ValueError("Missing probes")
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
    file.write_text(json.dumps(panel, allow_nan=False, separators=(",", ":")))
    (dst / "panel.sha256").write_text(sha(file) + "  panel.json\n")
    print(sha(selection), sha(file), len(book["records"]), len(grids))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("root", "scale", "route", "challenge", "source"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    prepare(args.root, args.scale, args.route, args.challenge, args.source)
