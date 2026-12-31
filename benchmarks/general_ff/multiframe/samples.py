"""Build a scaffold-disjoint confirmation set before opening any predictions."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
from challenge_panel import COVERAGE, DIAGNOSTIC, INVENTORY

import chemistry
import scaffold_registry as registry
from chemistry import features
from mbis import MbisRecord
from medium.medium_panel import candidate, stratum
from medium.validate_reference import checked, digest, read
from production.alternate import qualify
from production.panel_tables import inventory
from production.quantum import BASIS, SCALES
from production.validation_panel import NINE
from reference import points
from train import save_json

REGISTER = "bf9263ec2d80cb20fe93e2c07876402d3b8a4d261817579dbf0b34530afc0fca"
NETS = (-1, 0, 1)


def rank(tag, uid):
    return hashlib.sha256(f"general-ff-24|{tag}|{uid}".encode()).digest()


def identity(uid, smiles, key, net, shard, tag, n, edges):
    band = f"medium_{net}"
    mol = candidate(smiles, net, n, edges, band)
    if mol is None:
        return None
    z = chemistry.numbers(mol)
    if not registry.matches(mol, key) or (sum(z) - net) % 2:
        raise ValueError(uid)
    return dict(
        uid=uid,
        smiles=smiles,
        net=net,
        group=key,
        shard=shard,
        tag=tag,
        band=band,
        z=z,
        graph={k: v.tolist() for k, v in features(mol).items()},
    )


def select(a):
    books, _ = inventory(a.run, a.conditioned, a.route, a.challenge)
    blocked = {r["group"] for _, records in books.values() for r in records}
    if len(blocked) != 2864:
        raise ValueError("Incomplete exclusions")
    blocked.update(v[3] for v in read(checked(a.scale / "diagnostic.json", DIAGNOSTIC))["records"])
    blocked.update(
        v["group"] for v in read(checked(a.scale / "external/panel.json", NINE))["records"]
    )
    folder = a.scale / "coverage"
    files = read(checked(folder / "manifest.json", COVERAGE))
    pools = defaultdict(list)
    total = 0
    for i in range(8):
        with gzip.open(checked(folder / f"{i}.tsv.gz", files["parts"][str(i)]), "rt") as f:
            for line in f:
                uid, s, key, q, n, nb, tag, old = line.split()
                total += 1
                if int(old) or tag == "historic":
                    blocked.add(key)
                    continue
                if key in blocked:
                    continue
                q, n = int(q), int(n)
                band = stratum(q, n)
                if band == f"medium_{q}":
                    pools[q].append((rank(band, uid), uid, s, key, q, i, tag, n, int(nb)))
    if total != 643430 or len(blocked) != 22686:
        raise ValueError((total, len(blocked)))
    original_count = len(blocked)
    blocked = registry.project(blocked)
    assigned = set()
    rows = []
    for net in NETS:
        per = 0
        for _, uid, s, key, q, i, tag, n, nb in sorted(pools[net]):
            native = registry.eligible(key, registry.HELD)
            if native is None or native in blocked or native in assigned:
                continue
            if int(key[:8], 16) / 2**32 < 0.8:
                raise ValueError("Training group")
            record = identity(uid, s, key, q, i, tag, n, nb)
            if record is None:
                continue
            rows.append(record)
            assigned.add(native)
            per += 1
            if per == 256:
                break
    if (
        len(rows) != len(assigned)
        or Counter(o["net"] for o in rows) != {j: 256 for j in NETS}
        or assigned & blocked
    ):
        raise ValueError("Unexpected coverage")
    print("selected", total, len(blocked), len(assigned), flush=True)
    return dict(
        catalog=COVERAGE,
        blocked=original_count,
        blocked_molpy=len(blocked),
        scaffold_index=registry.INDEX,
        scanned=total,
        overlap=0,
        records=rows,
    )


def attach(rows, source):
    shards = read(checked(source / "inventory.json", INVENTORY))["shards"]
    for i, info in enumerate(shards):
        current = [r for r in rows if r["shard"] == i]
        if not current:
            continue
        file = checked(source / f"mbis-{i}" / info["hdf5"], info["hdf5_sha256"])
        with h5py.File(file) as data:
            for r in current:
                g = data[r["uid"]]
                density = MbisRecord(g, r["smiles"], r["z"], r["net"])
                x = density.x
                r.update(x=x.tolist(), alt=None, reference=density.reference())
        print("read", i, len(current), flush=True)


def write(root, name, selection, rows, **extra):
    folder = root / name
    folder.mkdir(exist_ok=True)
    target = folder / "panel.json"
    if target.exists():
        raise FileExistsError(target)
    selection.update(program=digest(Path(__file__)), molpy=mp.__version__, acceptance=REGISTER)
    pick = folder / "selection.json"
    save_json(selection, pick)
    (folder / "selection.sha256").write_text(digest(pick) + "  selection.json\n")
    grids = {
        f"{r['uid']}_base_{s}": points(r["z"], np.asarray(r["x"]), (s,), count=80, phase=0.31)
        for r in rows
        for s in SCALES
    }
    if len(grids) != 4 * len(rows):
        raise ValueError("Unexpected grid count")
    np.savez(folder / "points.npz", **grids)
    manifest = dict(
        records=rows,
        scales=SCALES,
        grid_level=4,
        origin="geometric centre",
        method="density-fitted RKS PBE0",
        spin=0,
        basis=BASIS,
        acceptance=REGISTER,
        points_sha256=digest(folder / "points.npz"),
        selection=digest(pick),
        **extra,
    )
    target.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False))
    (folder / "panel.sha256").write_text(digest(target) + "  panel.json\n")
    print(name, len(rows), digest(target), flush=True)
    return digest(target)


def distinct(rows, workers):
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(qualify, rows, chunksize=4))
    print(Counter((r["net"], r["reason"]) for r in results), flush=True)
    return results


def paired(rows, results, maximum):
    parent = {r["uid"]: r for r in rows}
    if len(parent) != len(rows) or list(parent) != [v["uid"] for v in results]:
        raise ValueError("Mismatched graphs")
    eligible = {
        net: sorted(
            [r for r in results if r["net"] == net and r["reason"] == "eligible"],
            key=lambda r: rank("alternate", r["uid"]),
        )
        for net in NETS
    }
    n = min(maximum, *(len(g) for g in eligible.values()))
    if n < 1:
        raise ValueError("Empty sample")
    out = []
    for net in NETS:
        for v in eligible[net][:n]:
            r = dict(parent[v["uid"]], x=v["x"], rmsd=v["rmsd"])
            del r["reference"]
            if r["net"] != v["net"] or r["group"] != v["group"] or r["rmsd"] < 0.2:
                raise ValueError("Mismatched pose")
            out.append(r)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "run", "scale", "conditioned", "route", "challenge"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    checked(a.root / "evidence/acceptance.md", REGISTER)
    info = select(a)
    data = [dict(row) for row in info["records"]]
    attach(data, a.run / "source")
    primary = write(a.root, "independent", info, data)
    poses = distinct(data, 8)
    second = paired(data, poses, 192)
    write(
        a.root,
        "alternate",
        dict(primary=primary, results=poses, selected=[r["uid"] for r in second]),
        second,
        primary=primary,
    )
