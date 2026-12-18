"""Reconstruct the locked MBIS groups using only the official molecular indices.

The old keys are opaque identifiers in signed-off source tables. Never derive a
new role by feeding a MolPy digest to the old hash cutoff. The audit records
every association, including merges and splits. It does not open target arrays.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import molpy as mp

from chemistry import SCAFFOLD_VERSION, group_key, mapped_mol, net_charge, numbers

INVENTORY = "27b5cf63d5e32db415d8254d05c24ec23c204c2fc4f9f138b4964d8482b685ae"
CENSUS = "9a88df1c663c37a547ac72b6626802b944436fb1df772369c23e35641fc811bb"
FIRST = "f5e6fc78b4211a676b7e70e0a0a5b697988f307c75c85f0f3c3362ecb09a48bf"
REST = "ba7d403ef8bc2934f0ae15da6d624933b012332cf8776ec7c0ea81854c50c92b"
ROLE = {"train": "fit", "known_held": "held", "new_held": "held", "reserved": "reserved"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed registered input {path}")
    return path


def implementation():
    """Identify both the Python adapter and the native MolPy extension."""
    from molpy import _core

    return dict(
        version=SCAFFOLD_VERSION,
        molpy=mp.__version__,
        extension=digest(Path(_core.__file__)),
        program=digest(Path(__file__)),
        chemistry=digest(Path(__file__).with_name("chemistry.py")),
    )


def book(path, expected):
    return json.loads(checked(path, expected).read_bytes())


def locked_rows(root, index, shard):
    """Match by UUID and source order, verifying the original split files first."""
    if shard == 0:
        first = book(root / "split-check.json", FIRST)
        rest = book(root / "extension/census.json", REST)
        if not (first["index"] == rest["index"] == index and first["split"] == rest["original"]):
            raise ValueError("Wrong initial census")
        path = checked(root / "split.tsv", first["split"])
        with path.open(encoding="ascii") as lines:
            for line in lines:
                uid, key, flag, q, n = line.split()
                yield uid, key, {"0": "fit", "1": "held"}[flag], [int(q), int(n)]
        path = checked(root / "extension/census.tsv", rest["files"])
    else:
        census = book(root / "census/manifest.json", CENSUS)
        folder = root / "census" / str(shard)
        meta = book(folder / "manifest.json", census["shards"][str(shard)])
        if meta["shard"] != shard or meta["index"] != index or meta["rejected"]:
            raise ValueError(f"Wrong census for shard {shard}")
        path = checked(folder / "census.tsv", meta["files"])
    with path.open(encoding="ascii") as lines:
        for line in lines:
            uid, key, flag, *fields = line.split()
            yield uid, key, ROLE[flag], [int(x) for x in fields]


def reconstruct(row, locked):
    uid, historical, role, counts = locked
    if row["uuid"] != uid:
        raise ValueError(f"Index order changed at {uid}")
    if role != "reserved" and (int(historical[:8], 16) / 2**32 < 0.8) != (role == "fit"):
        raise ValueError(f"Changed historical boundary for {uid}")
    try:
        graph = mapped_mol(row["mapped_isomeric_smiles"])
    except (RuntimeError, ValueError) as exc:
        return None, str(exc)[:240]
    z = numbers(graph)
    actual = [net_charge(graph), len(z), graph.n_bonds, sum(v > 1 for v in z), max(z)]
    if counts != actual[: len(counts)] or len(counts) not in (2, 3, 5):
        raise ValueError(f"Graph mismatch for {uid}: {counts}, {actual}")
    return group_key(graph), None


def audit(root, source, out, shard, limit=0):
    if limit < 0 or not 0 <= shard < 8:
        raise ValueError("Invalid audit bounds")
    manifest = book(source / "inventory.json", INVENTORY)
    entry = manifest["shards"][shard]
    stamp = entry["index_sha256"]
    path = checked(source / (entry["hdf5"] + ".csv"), stamp)
    out.mkdir(exist_ok=True, parents=True)
    groups = Counter()
    roles = Counter()
    errors = {}
    sequence = hashlib.sha256()
    with path.open(encoding="utf-8", newline="") as f:
        pairs = zip(csv.DictReader(f), locked_rows(root, stamp, shard), strict=True)
        for i, (row, locked) in enumerate(itertools.islice(pairs, limit or None), 1):
            if row["h5_file"] != entry["hdf5"]:
                raise ValueError("Index belongs to a different data file")
            uid, key, role, _ = locked
            native, error = reconstruct(row, locked)
            roles[role] += 1
            if error is None:
                groups[native, key, role] += 1
            else:
                errors[uid] = error
            sequence.update(f"{uid}\t{key}\t{role}\t{native or '-'}\n".encode("ascii"))
            if not i % 20000:
                print(shard, i, len(groups), len(errors), flush=True)
    if sum(roles.values()) != min(limit or entry["nominations"], entry["nominations"]):
        raise ValueError("Incomplete audit")
    file = out / f"groups-{shard}.tsv"
    with file.open("x", encoding="ascii") as target:
        for (native, key, role), size in sorted(groups.items()):
            target.write(f"{native}\t{key}\t{role}\t{size}\n")
    report = dict(
        source=stamp,
        shard=shard,
        **implementation(),
        rows=sum(roles.values()),
        roles=roles,
        groups=len(groups),
        association_sha256=digest(file),
        sequence_sha256=sequence.hexdigest(),
        rejected=errors,
    )
    with (out / f"shard-{shard}.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(shard, roles, len(groups), len(errors), flush=True)
    if errors:
        raise ValueError("Unresolved structures; do not use this assignment")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("shard", type=int, choices=range(8))
    cli.add_argument("--limit", type=int, default=0, help="Prefix for diagnosing input errors")
    options = cli.parse_args()
    audit(**vars(options))
