"""Re-encode seven MBIS indices with MolPy and preserve unambiguous parent roles."""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing
from collections import Counter
from pathlib import Path

import molpy as mp

import chemistry
import scaffold_registry as registry
from chemistry import group_key, mapped_mol
from extend_density import CENSUS, NATIVE_CENSUS
from ion_model import ION_PANEL
from packed import sha
from train import PANEL, SPLIT, read_json, save_json

INVENTORY = "27b5cf63d5e32db415d8254d05c24ec23c204c2fc4f9f138b4964d8482b685ae"


def inventory(root):
    path = root / "source/inventory.json"
    if sha(path) != INVENTORY:
        raise ValueError("Changed inventory")
    return read_json(path)["shards"]


def existing(root, *, native=False):
    """Read the first shard in one namespace, including every discarded UUID.

    The signed prefix still uses original IDs. The native extension was
    already encoded by MolPy and must never be translated a second time.
    """
    known = set()
    blocked = set()
    uids = set()
    census = NATIVE_CENSUS if native else CENSUS
    for path, digest in [(root / "split.tsv", SPLIT), (root / "extension/census.tsv", census)]:
        if sha(path) != digest:
            raise ValueError("Changed parent split")
        with path.open() as f:
            for line in f:
                uid, group, *_ = line.split()
                if uid in uids:
                    raise ValueError(f"Duplicate parent UUID {uid}")
                uids.add(uid)
                known.add(group)
        if native and digest == SPLIT:
            known = registry.project(known)
    for name, digest in [("qm", PANEL), ("ion_qm", ION_PANEL)]:
        path = root / name / "panel.json"
        if sha(path) != digest:
            raise ValueError("Changed primary panel")
        blocked.update(r["group"] for r in read_json(path)["records"])
    if len(uids) != 430906 or len(blocked) != 118:
        raise ValueError("Wrong parent counts")
    return known, registry.project(blocked) if native else blocked, uids


def parse(rows):
    out = []
    for uid, s in rows:
        try:
            m = mapped_mol(s)
            z = chemistry.numbers(m)
            fields = [
                group_key(m),
                chemistry.net_charge(m),
                len(z),
                m.n_bonds,
                sum(a > 1 for a in z),
                max(z),
            ]
        except ValueError as exc:
            fields = [None, str(exc)]
        out.append((uid, *fields))
    return out


def provenance():
    return dict(
        molpy=mp.__version__,
        extension=sha(Path(mp._core.__file__)),
        chemistry=sha(Path(chemistry.__file__)),
        scaffold_index=registry.INDEX,
        code=sha(Path(__file__)),
        original=SPLIT,
        census=NATIVE_CENSUS,
        panels=[PANEL, ION_PANEL],
    )


def one(root, source, shard, pool, known, blocked, uids):
    n = shard["shard"]
    path = source / (shard["hdf5"] + ".csv")
    if sha(path) != shard["index_sha256"]:
        raise ValueError("Index digest mismatch")
    dest = root / "census" / str(n)
    dest.mkdir(exist_ok=True, parents=True)
    manifest = dest / "manifest.json"
    target = dest / "census.tsv"
    reject = dest / "rejected.json"
    if manifest.is_file():
        book = read_json(manifest)
        if (
            book["index"] != sha(path)
            or book["files"] != sha(target)
            or book["rejections"] != sha(reject)
            or book["shard"] != n
            or book["rejected"]
            or any(book[k] != v for k, v in provenance().items())
        ):
            raise ValueError("Stale census")
        previous = len(uids)
        with target.open() as f:
            uids.update(r.split()[0] for r in f)
        uids.update(read_json(reject))
        if len(uids) - previous != shard["nominations"]:
            raise ValueError("Wrong previous count")
        return book
    counts = Counter()
    rejected = {}
    groups = {}
    with path.open() as f, target.with_suffix(".tmp").open("w") as out:
        reader = csv.DictReader(f)

        def entries():
            for r in reader:
                if r["h5_file"] != shard["hdf5"]:
                    raise ValueError("Wrong shard")
                yield r["uuid"], r["mapped_isomeric_smiles"]

        for i, batch in enumerate(pool.imap(parse, itertools.batched(entries(), 512)), 1):
            for uid, group, *data in batch:
                if uid in uids:
                    raise ValueError(f"Duplicate {uid}")
                uids.add(uid)
                if group is None:
                    rejected[uid] = data[0]
                    continue
                net = data[0]
                part = registry.partition(group, known, blocked)
                if groups.setdefault(group, part) != part:
                    raise ValueError("Mixed group")
                sign = "positive" if net > 0 else "negative" if net < 0 else "neutral"
                counts[part + "/" + sign] += 1
                print(uid, group, part, *data, sep="\t", file=out)
            if i % 100 == 0:
                print(n, i * 512, len(rejected), flush=True)
    if rejected or sum(counts.values()) != shard["nominations"]:
        raise ValueError(f"Incomplete census {n}. First failures {list(rejected.items())[:3]}")
    target.with_suffix(".tmp").replace(target)
    save_json(rejected, reject)
    book = dict(
        files=sha(target),
        index=sha(path),
        shard=n,
        **provenance(),
        counts=dict(counts),
        groups=dict(Counter(groups.values())),
        rejected=len(rejected),
        rejections=sha(reject),
    )
    save_json(book, manifest)
    return book


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("indices", type=Path)
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    root = args.root
    entries = inventory(root)
    known, blocked, uids = existing(root, native=True)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i in (7, 1, 2, 3, 4, 5, 6):
            book = one(root, args.indices, entries[i], pool, known, blocked, uids)
            print("finished", i, book, flush=True)
    if len(uids) != 3082151:
        raise ValueError("Incomplete inventory")
    save_json(
        dict(
            count=len(uids),
            shards={str(i): sha(root / f"census/{i}/manifest.json") for i in range(1, 8)},
        ),
        root / "census/manifest.json",
    )


if __name__ == "__main__":
    main()
