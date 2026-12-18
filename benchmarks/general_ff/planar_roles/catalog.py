"""Pre-register planar motif candidates by original split and a label-independent cap."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import molpy as mp

import chemistry
import scaffold_registry as registry
from field_response import common as c
from planar_roles import roles

SPEC = "07da2df3a30c1aadc8634432b509fcb32fdaa70123fc203c361b6d16ba09dc95"
MANIFEST = {
    1: "4845ae2d91744028b2b6738ebf0b9e152e306837fd6a690bce98e0875ff1f2a7",
    2: "370b072e1aae518d97e0d014cd9377d25a88c520ca895c3fd5002eb9990e6781",
}
SOURCE = {
    1: "4acc3cf77d13001105b5d70631295ff24e3974310fdd87ef1926803791c7b3cb",
    2: "1e032f9d565dfa2d44f7f0448f66fa943c1fc20ec5c1df3f4112db12f680e416",
}
CAP = {1: 6000, 2: 2000}
# Only an exact combinatorial prefilter. No positions, names or labels in selection.
SCAN = mp.perceive.SmartsPattern("[#6,#7;D3](-[D1])(-[D1])~[#6;D3]")


def metadata(data, shard):
    folder = data / str(shard)
    d = c.read(folder / "manifest.json", MANIFEST[shard])
    origin = c.read(folder / "source.json", SOURCE[shard])
    c.require(
        d["shard"] == shard
        and d["index"] == origin["index_sha256"] == c.digest(folder / "index.csv")
        and d["files"] == c.digest(folder / "census.tsv")
        and registry.original_census(d)
        and not d["rejected"],
        "Wrong corpus",
    )
    return d, origin


def run(a):
    c.require(c.digest(a.root / "evidence/spec.md") == SPEC, "Different design")
    shard = a.shard
    folder = a.data / str(shard)
    meta, source = metadata(a.data, shard)
    prior = set()
    if shard == 2:
        metadata(a.data, 1)
        with (a.data / "1/census.tsv").open() as f:
            prior = {line.split()[1] for line in f}
    prior = registry.project(prior)
    seen = set()
    qualifies = Counter()
    rows = []
    counts = Counter()
    with (folder / "census.tsv").open() as split, (folder / "index.csv").open() as index:
        for r, s in zip(csv.DictReader(index), split, strict=True):
            counts["total"] += 1
            uid, key, status, charge, n, e, *_ = s.split()
            c.require(r["uuid"] == uid, "Wrong row order")
            if charge != "0" or int(n) > 80:
                continue
            if (shard == 1 and status != "train") or (
                shard == 2
                and (status not in ("known_held", "new_held") or registry.native(key) in prior)
            ):
                continue
            c.require((int(key[:8], 16) / 2**32 < 0.8) == (shard == 1), "Unexpected split")
            counts["candidates"] += 1
            smi = r["mapped_isomeric_smiles"]
            if not SCAN.has_match(chemistry.read_graph(smi)):
                continue
            counts["matched"] += 1
            mol, g, roles_here = roles.parse(smi)
            if not roles_here:
                continue
            c.require(
                registry.matches(mol, key) and mol.n_atoms == int(n) and mol.n_bonds == int(e),
                "Graph mismatch",
            )
            counts["molecules"] += 1
            counts["centers"] += len(roles_here)
            if len(roles_here) > 1:
                counts["multiple"] += 1
            for k in roles_here:
                qualifies[k.family] += 1
            native = registry.eligible(key, registry.FIT if shard == 1 else registry.HELD)
            if native is None or native in seen:
                continue
            seen.add(native)
            if len(rows) < CAP[shard]:
                rows.append(dict(uid=uid, smiles=smi, group=key, status=status, roles=roles_here))
            if len(seen) % 1000 == 0:
                print(counts["total"], len(seen))
    counts["groups"] = len(seen)
    counts["kept"] = len(rows)
    c.require(counts["total"] == source["nominations"] and len(rows) > 0, "Missing records")
    print(shard, counts, qualifies)
    print(
        c.save(
            a.dest,
            dict(
                spec=SPEC,
                program=c.digest(__file__),
                roles=c.digest(roles.__file__),
                chemistry=c.digest(chemistry.__file__),
                molpy=mp.__version__,
                extension=c.digest(mp._core.__file__),
                shard=shard,
                source=SOURCE[shard],
                manifest=MANIFEST[shard],
                counts=dict(counts),
                matched=dict(qualifies),
                cap=CAP[shard],
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("shard", type=int)
    run(p.parse_args())
