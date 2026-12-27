"""Audit the raw MBIS geometries for the registered production and monitor rows.

The training protocol and the tighter classical export checks have different
purposes. Report their overlap without rewriting a split, a graph or a label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import molpy as mp
import native_split as native
import numpy as np
from large_data import verified
from train_scale import TRAINING

import chemistry
import qm_geometry
from field_response.common import digest, read, require, save
from production import geometry


def count_findings(counts, issues):
    """Count molecules once per condition even when multiple pairs are flagged."""
    counts["total"] += 1
    if not issues:
        return
    counts["flagged"] += 1
    counts.update({item["kind"] for item in issues})
    stretched = {i for item in issues if item["kind"] == "long_bond" for i in item["maps"]}
    contacts = {i for item in issues if item["kind"] == "short_contact" for i in item["maps"]}
    if stretched & contacts:
        counts["shared_atom"] += 1


def inspect_shard(root, shard, stamp):
    base = root / f"source/mbis-{shard}"
    index = base / "index.csv"
    spec, folder, _ = native.catalogue(root, shard, index)
    path = native.source(root, shard, base)
    audit = read(verified(root, f"charge-audit/{shard}.json", stamp))
    require(audit["shard"] == shard and audit["source"] == spec["hdf5_sha256"], "Wrong audit")
    removed = {r["uid"] for r in audit["issues"]}
    groups = {k: Counter() for k in ("active", "excluded", "monitor")}
    train_order = hashlib.sha256()
    flagged = hashlib.sha256()
    order = []
    excluded = []
    monitor_rows = []
    records = []
    space = mp.Box(mp.core.Cell.undefined())
    with h5py.File(path, "r") as source:
        for j, (row, part) in enumerate(native.joined(root, shard, index, folder)):
            uid, text, key, charge, n, e = row
            monitor = shard == 0 and j < 70000 and part == "held"
            if (not monitor and part != "train") or uid in removed:
                continue
            raw = source[uid]
            mol = chemistry.mapped_mol(text)
            require(
                mol.n_atoms == n
                and (e is None or mol.n_bonds == e)
                and mol.net_formal_charge() == charge
                and chemistry.group_key(mol) == key
                and np.array_equal(mol.atomic_numbers(), raw["atomic_numbers"][:, 0])
                and raw["mapped_isomeric_smiles"].asstr()[()] == text,
                f"Different mapped graph for {uid}",
            )
            x, _ = mp.op.center_points(raw["coords"][:].astype(float, copy=False))
            lengths = space.bond_lengths(x, mol.topology().bonds())
            outside = lengths.min() < geometry.LIMITS[0] or lengths.max() > geometry.LIMITS[1]
            group = "monitor" if monitor else "excluded" if outside else "active"
            if outside:
                require(not monitor, "Unexpected monitor exclusion")
                excluded.append(uid)
            if monitor:
                monitor_rows.append(len(order))
            else:
                train_order.update((uid + "\n").encode())
            order.append(uid)
            issues = qm_geometry.findings(mol, x)
            count_findings(groups[group], issues)
            if issues:
                encoded = json.dumps([uid, issues], sort_keys=True, allow_nan=False)
                flagged.update((encoded + "\n").encode())
                records.append(dict(uid=uid, source_row=j, group=group, net=charge, issues=issues))
    require(train_order.hexdigest() == audit["order"], "Changed charge admission or row order")
    print(shard, groups, flush=True)
    result = dict(
        shard=shard,
        source=spec["hdf5_sha256"],
        counts=groups,
        records=records,
        findings_sha256=flagged.hexdigest(),
    )
    return result, order, excluded, monitor_rows


def run(root, output, workers):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    book = read(root / "training.json", TRAINING)
    folder = root / "resident"
    proof = read(folder / "verified.json")
    info = read(folder / "manifest.json", proof["manifest"])
    prior = read(folder / "geometry.json", proof["geometry"])
    require(
        book["extension"] == digest(mp._core.__file__) == prior["extension"]
        and proof["training"] == info["training"] == prior["training"] == TRAINING
        and info["geometry"] == proof["geometry"]
        and prior["limits_angstrom"] == list(geometry.LIMITS)
        and prior["source"] == digest(geometry.__file__)
        and set(book["audits"]) == set(map(str, range(8))),
        "Changed training or geometry protocol",
    )
    totals = {k: Counter() for k in ("active", "excluded", "monitor")}
    shards, ordered, excluded, monitor = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(inspect_shard, root, i, book["audits"][str(i)]) for i in range(8)]
        for task in tasks:
            detail, uids, rejected, held = task.result()
            monitor.extend(len(ordered) + i for i in held)
            ordered.extend(uids)
            excluded.extend(rejected)
            shards.append(detail)
            for k, counts in detail["counts"].items():
                totals[k].update(counts)
    require(
        geometry.uid_hash(ordered) == info["uid_sha"] == prior["uid_sha"]
        and geometry.hash_array(np.asarray(monitor, dtype=np.int64)) == prior["held"]
        and excluded == [row["uid"] for row in prior["quarantine"]]
        and all(ordered[row["index"]] == row["uid"] for row in prior["quarantine"])
        and totals["active"]["total"] == proof["geometry_train_count"]
        and totals["monitor"]["total"] == proof["validation_count"]
        and totals["excluded"]["total"] + totals["active"]["total"] == book["count"],
        "Different geometry population",
    )
    print(totals)
    print(
        save(
            output,
            dict(
                program=digest(__file__),
                geometry=digest(qm_geometry.__file__),
                chemistry=digest(chemistry.__file__),
                training=TRAINING,
                extension=book["extension"],
                production=proof["geometry"],
                uids=prior["uid_sha"],
                source_row="zero-based index.csv data row within its shard",
                numbering="one-based maps for distances, zero-based atom rows in stereo errors",
                totals=totals,
                shards=shards,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    run(**vars(parser.parse_args()))
