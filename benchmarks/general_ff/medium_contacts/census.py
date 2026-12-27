"""Enumerate moderate-size neutral graphs in the authenticated R1 training roster.

Read identities only. No MBIS geometry, molecular property or interaction label is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import molpy as mp
from census_all import inventory

import chemistry
import scaffold_registry as registry
from chemistry import mapped_mol
from cross_domain.reserve import skeleton
from generalization import organic, placement, shef
from halogen_contacts.audit import DESIGN
from medium.cache import TRAINING
from multiframe.training_samples import index
from nonbonded.identity import digest, hashtext, key, read, save
from rank_validation.pool import POSES

SEED = "general-ff-64|"


def excluded(ctx):
    labels = shef.prior(ctx.fit, ctx.old, ctx.atlas)
    labels |= set(read(ctx.organic / "records/shef.json", organic.SHEF)["labels"].values())
    ids = {s for k in labels for s in k.split("\n")}
    for f, h in (
        (ctx.organic / "data/poses.json", POSES),
        (ctx.halogen / "records/design.json", DESIGN),
    ):
        ids.update(r["key"] for r in read(f, h)["monomers"].values())
    return {skeleton(s) for s in ids}


def members(root, shard):
    table, active = index(root)
    base = read(root / "training.json", TRAINING)
    split = read(root / "split-all.json", base["split"])
    h = read(root / "census/manifest.json", split["census"])
    offset = sum(v for k, v in split["shards"]["0"].items() if k.startswith("train/")) + len(
        table["held"]
    )
    for j in range(1, shard + 1):
        audit = read(root / f"charge-audit/{j}.json", base["audits"][str(j)])
        if j < shard:
            offset += audit["retained"]
    skip = {r["uid"] for r in audit["issues"] if r["train"]}
    d = root / "census" / str(shard)
    stamp = read(d / "manifest.json", h["shards"][str(shard)])
    path = d / "census.tsv"
    if digest(path) != stamp["files"]:
        raise ValueError("Invalid census")
    retained = {}
    pos = offset
    order = hashlib.sha256()
    with path.open() as f:
        for line in f:
            uid, group, split, net, n, b, heavy, largest = line.split()
            if split != "train" or uid in skip:
                continue
            net, n, b, heavy, largest = map(int, (net, n, b, heavy, largest))
            if (
                int(group[:8], 16) / 2**32 >= 0.8
                or table["train"][pos - len(table["held"])] != pos
                or tuple(table["sizes"][pos, :2]) != (n, b)
                or table["net"][pos] != net
            ):
                raise ValueError("Training roster mismatch")
            if (
                net == 0
                and 10 <= n <= 17
                and 4 <= heavy <= 8
                and largest <= 17
                and active[pos]
                and registry.separate(group, registry.FIT)
            ):
                retained[uid] = (group, n, b, pos)
            order.update((uid + "\n").encode())
            pos += 1
    if order.hexdigest() != audit["order"] or pos - offset != audit["retained"]:
        raise ValueError("Incorrect training order")
    return retained, stamp["files"]


def info(smiles, group, n, b):
    mol = mapped_mol(smiles)
    if (
        not registry.matches(mol, group)
        or chemistry.net_charge(mol)
        or mol.n_atoms != n
        or mol.n_bonds != b
    ):
        raise ValueError("Invalid graph identity")
    z = mol.atomic_numbers().tolist()
    if (
        6 not in z
        or 1 not in z
        or mol.formal_charges().any()
        or any(mol.atoms["isotope"])
        or not set(z) <= set(placement.AOS)
    ):
        return None
    t = key(mol)
    raw = mp.io.smiles.write_smiles(
        mp.perceive.remove_hydrogens(mol),
        canonical=True,
        hydrogens="organic_subset",
        include_stereo=True,
    )
    return dict(
        raw=raw,
        key=t,
        category=placement.species(z),
        basis=sum(placement.AOS[k] for k in z),
        heavy=n - z.count(1),
        n=n,
        diameter=int(chemistry.distance_matrix(mol).max()),
        skeleton=skeleton(t),
    )


def scan(a):
    block = excluded(a)
    print("Prior skeletons", len(block), flush=True)
    records, stamp = members(a.run, a.shard)
    print("Screened", len(records), flush=True)
    inv = inventory(a.run)[a.shard]
    path = a.run / f"source/mbis-{a.shard}/index.csv"
    if digest(path) != inv["index_sha256"]:
        raise ValueError("Changed source")
    groups = []
    skipped = Counter()
    with path.open() as f:
        for r in csv.DictReader(f):
            uid = r["uuid"]
            if uid not in records:
                continue
            if r["h5_file"] != inv["hdf5"]:
                raise ValueError("Wrong shard")
            group, n, b, pos = records.pop(uid)
            data = info(r["mapped_isomeric_smiles"], group, n, b)
            if data is None:
                skipped["domain"] += 1
            elif data["skeleton"] in block:
                skipped["reserved"] += 1
            else:
                groups.append(dict(data, uid=uid, group=group, resident=pos))
    if records:
        raise ValueError("Missing identities")
    filtered = {}
    for r in sorted(groups, key=lambda x: hashtext(SEED + "census|" + x["uid"])):
        filtered.setdefault(r["skeleton"], r)
    skipped["duplicate"] = len(groups) - len(filtered)
    print(
        "Removed",
        skipped,
        "eligible",
        len(filtered),
        Counter(r["category"] for r in filtered.values()),
        Counter((r["category"], r["heavy"]) for r in filtered.values()),
        flush=True,
    )
    return save(
        a.out,
        dict(
            inputs=dict(training=TRAINING, source=inv["index_sha256"], shard=a.shard, census=stamp),
            code=digest(Path(__file__)),
            molpy=mp.__version__,
            excluded=hashtext("\n".join(sorted(block))),
            blocked=len(block),
            skipped=dict(skipped),
            records=list(filtered.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "fit", "old", "atlas", "organic", "halogen", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--shard", type=int, choices=range(1, 8), default=1)
    print(scan(p.parse_args()))
