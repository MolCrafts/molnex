"""Validate every map, label, shell and multipole against the sealed MolPy split."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

import chemistry
import native_split as native
import scaffold_registry as registry
from extend_density import CENSUS
from large_data import verified
from mbis import CHARGE_LIMIT, MOMENT_LIMIT, ChargeMismatch, MbisRecord
from packed import sha
from project_roles import EXCLUDED
from train import SPLIT, read_json, save_json

LIMIT = CHARGE_LIMIT
NATIVE_SPLIT_ALL = "2cc38aa5cc1800f7b55f2101eb7c7b36c706369a12106cb12cd231a6cfb100f9"
BAD_CHARGE = -0.8372597961463517


def rows(root, i, split):
    """Read historical memberships for published-model coverage reports only."""
    if i == 0:
        paths = [verified(root, "split.tsv", SPLIT), verified(root, "extension/census.tsv", CENSUS)]
    else:
        books = read_json(verified(root, "census/manifest.json", split["census"]))
        folder = root / "census" / str(i)
        book = read_json(verified(folder, "manifest.json", books["shards"][str(i)]))
        paths = [verified(folder, "census.tsv", book["files"])]
    for p in paths:
        with p.open() as f:
            for line in f:
                uid, group, tag, net, *_ = line.split()
                learn = tag == "0" if p.name == "split.tsv" else tag == "train"
                yield uid, group, learn, int(net)


def split_book(root):
    split = read_json(verified(root, "split-all.json", NATIVE_SPLIT_ALL))
    base = Path(__file__).parent
    verified(base, "seal_splits.py", split["code"])
    verified(base, "native_split.py", split["reader"])
    verified(root, "census/manifest.json", split["census"])
    if split["expected"] != native.EXPECTED or split["registry"] != registry.INDEX:
        raise ValueError("Unregistered scaffold partition")
    return split


def check_task(item):
    path, batch = item
    records = []
    issues = []
    errors = np.zeros(4)
    atoms = bonds = 0
    with h5py.File(path, "r") as f:
        for (uid, smiles, group, net, n, e), role in batch:
            try:
                mol = chemistry.mapped_mol(smiles)
                if (
                    mol.n_atoms != n
                    or (e is not None and mol.n_bonds != e)
                    or chemistry.net_charge(mol) != net
                    or chemistry.group_key(mol) != group
                ):
                    raise ValueError("Graph metadata or MolPy scaffold mismatch")
                data = MbisRecord(f[uid], smiles, chemistry.numbers(mol), net)
            except ChargeMismatch as exc:
                issues.append(
                    dict(
                        uid=uid,
                        group=group,
                        train=role == "train",
                        formal=net,
                        charge=exc.charge,
                        error=abs(exc.charge - net),
                    )
                )
                ok = False
            except Exception as exc:
                raise ValueError(f"Invalid MBIS record {uid}: {exc}") from exc
            else:
                errors = np.maximum(errors, data.errors)
                ok = True
                if role == "train":
                    atoms += mol.n_atoms
                    bonds += mol.n_bonds
            records.append((uid, role, net, ok))
    return records, issues, errors, atoms, bonds


def validate(audit, shard, split, spec):
    """Accept only a reproduced, previously reviewed charge discrepancy."""
    key = str(shard)
    expect = native.expected()["shards"][key]
    p = Path(__file__).resolve()
    issues = audit["issues"]
    if shard in EXCLUDED:
        if len(issues) != 1:
            raise ValueError("The reviewed MBIS exception was not reproduced")
        issue = issues[0]
        if (
            issue["uid"] != EXCLUDED[shard]
            or issue["formal"] != 0
            or not issue["train"]
            or issue["charge"] != BAD_CHARGE
            or issue["error"] != abs(BAD_CHARGE)
            or issue["group"] != "5d3d59a990972f089824e0881202bb4fdd5481e8fad99769f4ed4446b3129f80"
        ):
            raise ValueError("Unexpected charge discrepancy")
    elif issues:
        raise ValueError(f"Unreviewed charge discrepancies {issues[:3]}")
    maxima = np.asarray(audit["max_errors"], dtype=float)
    if (
        audit["shard"] != shard
        or audit["split"] != NATIVE_SPLIT_ALL
        or audit["limit"] != LIMIT
        or audit["source"] != spec["hdf5_sha256"]
        or audit["total"] != spec["nominations"]
        or audit["counts"] != split["shards"][key]
        or audit["train"] != expect["counts"]["train"]
        or audit["train"] - len(issues) != audit["retained"]
        or audit["nominations"] != split["training_order"][key]
        or audit["order"] != expect["eligible"]
        or audit["retained"] != expect["accepted"]["molecules"]
        or audit["atoms"] != expect["accepted"]["atoms"]
        or (shard and audit["edges"] != expect["accepted"]["edges"])
        or audit["code"] != sha(p)
        or audit["adapter"] != sha(p.parent.parent / "mbis.py")
        or maxima.shape != (4,)
        or not np.isfinite(maxima).all()
        or min(maxima) < 0
        or maxima[0] > LIMIT
        or max(maxima[1:]) > MOMENT_LIMIT
    ):
        raise ValueError(f"Unverified MBIS label audit for shard {shard}")
    return audit


def check(root, source, shard, pool):
    split = split_book(root)
    directory = source / f"mbis-{shard}"
    index = directory / "index.csv"
    spec, folder, _ = native.catalogue(root, shard, index)
    h5 = native.source(root, shard, directory)
    records = native.joined(root, shard, index, folder)
    tasks = ((h5, batch) for batch in itertools.batched(records, 1024))
    order = hashlib.sha256()
    kept = hashlib.sha256()
    counts = Counter()
    issues = []
    maxima = np.zeros(4)
    train = retained = atoms = edges = 0
    for j, (group, bad, err, na, ne) in enumerate(pool.imap(check_task, tasks), 1):
        issues.extend(bad)
        maxima = np.maximum(maxima, err)
        atoms += na
        edges += ne
        for uid, part, q, ok in group:
            counts[part + "/" + native.sign(q)] += 1
            if part == "train":
                order.update((uid + "\n").encode())
                train += 1
                if ok:
                    kept.update((uid + "\n").encode())
                    retained += 1
        if j % 50 == 0:
            print(shard, sum(counts.values()), retained, len(issues), flush=True)
    result = dict(
        shard=shard,
        split=NATIVE_SPLIT_ALL,
        limit=LIMIT,
        source=spec["hdf5_sha256"],
        total=sum(counts.values()),
        counts=counts,
        train=train,
        retained=retained,
        atoms=atoms,
        edges=edges,
        nominations=order.hexdigest(),
        order=kept.hexdigest(),
        issues=issues,
        max_errors=maxima.tolist(),
        code=sha(Path(__file__)),
        adapter=sha(Path(__file__).parent.parent / "mbis.py"),
    )
    validate(result, shard, split, spec)
    dest = root / "charge-audit" / f"{shard}.json"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists() and read_json(dest) != result:
        raise ValueError("Changed audit")
    save_json(result, dest)
    print("verified", shard, result["total"], train, retained, maxima, issues, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("shards", type=int, nargs="+", choices=range(8))
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i in args.shards:
            check(args.root, args.source, i, pool)
