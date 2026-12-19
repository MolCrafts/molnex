"""Build one verified shard of the full-data experiment, independent of device jobs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import multiprocessing as mp
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import native_split as native
import scaffold_registry as registry
from audit_charges import split_book, validate
from census_all import inventory
from extend_density import FILES, NATIVE_CENSUS, density_block
from packed import sha
from permanent import NATIVE_DENSITY
from reference import VERSION
from train import atomic_save, read_json, save_json

BLOCK = 1024


def code():
    folder = Path(__file__).parent
    return {
        str(p.relative_to(folder.parent)): sha(p)
        for p in (
            *(folder.parent / f for f in FILES),
            folder / "census_all.py",
            folder / "prepare_all.py",
            folder / "native_split.py",
            folder / "native_roles.json",
            folder / "project_roles.py",
            folder / "audit_charges.py",
        )
    }


def catalogue(root, shard, index):
    """The historical branch is for readers of archived panels only."""
    if sha(root / "extension/census.tsv") == NATIVE_CENSUS:
        return native.catalogue(root, shard, index)
    source = inventory(root)[shard]
    folder = root / "census" / str(shard)
    from scaffold_audit import CENSUS
    from scaffold_audit import book as verified_book

    ledger = verified_book(root / "census/manifest.json", CENSUS)
    book = verified_book(folder / "manifest.json", ledger["shards"][str(shard)])
    if (
        sha(index) != source["index_sha256"]
        or book["index"] != source["index_sha256"]
        or sha(folder / "census.tsv") != book["files"]
        or sha(folder / "rejected.json") != book["rejections"]
        or not registry.original_census(book)
        or book["shard"] != shard
    ):
        raise ValueError("Unverified census")
    return source, folder, book


def entries(folder, index):
    rejected = read_json(folder / "rejected.json")
    with index.open() as raw, (folder / "census.tsv").open() as table:
        rows = (r for r in csv.DictReader(raw) if r["uuid"] not in rejected)
        for item, line in zip(rows, table, strict=True):
            uid, group, part, net, n, e, heavy, maximum = line.split()
            if item["uuid"] != uid:
                raise ValueError("UUID does not match source index")
            yield (
                (uid, item["mapped_isomeric_smiles"], group, int(net), int(n), int(e)),
                part,
                int(heavy),
                int(maximum),
            )


def pack(rows, shard_id, h5, output):
    name = f"train-{shard_id:04d}.pt"
    data, errors = density_block(h5, rows)
    count, atoms, edges = len(data["uid"]), len(data["z"]), len(data["pairs"])
    if data["uid"] != [r[0] for r in rows] or count != len(rows):
        raise ValueError("Incomplete graph block")
    for key in ("node", "edge"):
        dense = data[key]
        reduced = dense.to(torch.float16)
        if not torch.equal(reduced.double(), dense):
            raise ValueError("Discrete data cannot be represented losslessly")
        data[key] = reduced
    z = data["z"]
    slots = {}
    for element in z.unique().tolist():
        ns = data["shell_count"][z == element].unique()
        if len(ns) != 1:
            raise ValueError(f"Multiple shell counts for {element}")
        slots[str(element)] = int(ns[0])
    dest = output / name
    atomic_save(data, dest)
    return dict(
        name=name,
        sha256=sha(dest),
        count=count,
        atoms=atoms,
        edges=edges,
        errors=errors.tolist(),
        slots=slots,
        bytes=dest.stat().st_size,
        min_z=int(z.min()),
        max_z=int(z.max()),
    )


def block(task):
    return pack(*task)


def accepted(records, audit, counts, order):
    """Exclude only reviewed molecules without reordering or replacing them."""
    removed = {item["uid"]: item for item in audit["issues"]}
    for row, part in records:
        uid, _, group, net, _, _ = row
        if uid in removed:
            issue = removed.pop(uid)
            if part != "train" or issue["group"] != group or issue["formal"] != net:
                raise ValueError(f"Changed exclusion {uid}")
            continue
        if part == "train":
            counts[native.sign(net)] += 1
            order.update((uid + "\n").encode())
            yield row
    if removed:
        raise ValueError("Missing registered exclusion")


def prepare(root, shard, index, h5, workers):
    if not 1 <= shard <= 7:
        raise ValueError("Use the separate prefix and extension for shard zero")
    split = split_book(root)
    spec, folder, book = native.catalogue(root, shard, index)
    path = root / "charge-audit" / f"{shard}.json"
    audit = validate(read_json(path), shard, split, spec)
    if sha(h5) != spec["hdf5_sha256"] or sha(root / "density/manifest.json") != NATIVE_DENSITY:
        raise ValueError("Wrong HDF5 shard or density prior")
    dest = root / "partitions" / str(shard)
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    counts = Counter()
    order = hashlib.sha256()
    rows = accepted(native.joined(root, shard, index, folder), audit, counts, order)
    torch.set_num_threads(1)
    registry.registry().roles
    prior = read_json(root / "density/manifest.json")["elements"]
    blocks = []
    slots = {}
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{shard}-") as tmp:
        out = Path(tmp)
        tasks = ((batch, j, h5, out) for j, batch in enumerate(itertools.batched(rows, BLOCK)))
        with mp.get_context("fork").Pool(workers) as pool:
            for entry in pool.imap(block, tasks):
                blocks.append(entry)
                for z, s in entry["slots"].items():
                    if slots.setdefault(z, s) != s or prior[z]["slots"] != s:
                        raise ValueError(f"Wrong shell count for {z}")
                if len(blocks) % 20 == 0:
                    print("shard", shard, len(blocks), flush=True)
        totals = {k: sum(b[k] for b in blocks) for k in ("count", "atoms", "edges", "bytes")}
        if (
            totals["count"] != sum(counts.values())
            or totals["count"] != audit["retained"]
            or order.hexdigest() != audit["order"]
            or totals["atoms"] != audit["atoms"]
            or totals["edges"] != audit["edges"]
        ):
            raise ValueError("Incorrect eligible partition or training order")
        summary = dict(
            shard=shard,
            source=spec,
            version=VERSION,
            census=book["files"],
            extension=book["extension"],
            registry=registry.INDEX,
            code=code(),
            audit=sha(path),
            order=order.hexdigest(),
            counts=counts,
            **totals,
            slots=slots,
            errors=np.max([b["errors"] for b in blocks], axis=0).tolist(),
            storage="Exact float16 for discrete node and edge features. All other floats fp64.",
            blocks={b["name"]: b["sha256"] for b in blocks},
        )
        save_json(summary, out / "manifest.json")
        out.rename(dest)
    print("verified", shard, totals, counts, summary["errors"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("shard", type=int)
    cli.add_argument("index", type=Path)
    cli.add_argument("h5", type=Path)
    cli.add_argument("--workers", type=int, default=16)
    args = cli.parse_args()
    prepare(args.root, args.shard, args.index, args.h5, args.workers)
