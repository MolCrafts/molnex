"""Census the rest of the pinned MBIS shard without opening any evaluation targets."""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing
from collections import Counter
from pathlib import Path

import molpy as mp

import chemistry
import scaffold_audit
import scaffold_registry as registry
from chemistry import group_key, mapped_mol
from packed import sha
from train import PANEL, SPLIT, read_json, save_json


def parse(batch):
    rows = []
    for uid, smiles in batch:
        try:
            mol = mapped_mol(smiles)
        except ValueError as e:
            rows.append((uid, None, str(e)))
            continue
        rows.append(
            (
                uid,
                group_key(mol),
                chemistry.net_charge(mol),
                mol.n_atoms,
                mol.n_bonds,
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    root = args.root
    initial = scaffold_audit.book(root / "split-check.json", scaffold_audit.FIRST)
    if (
        sha(root / "split.tsv") != SPLIT
        or sha(root / "qm/panel.json") != PANEL
        or sha(args.index) != initial["index"]
    ):
        raise ValueError("Unexpected inputs")
    original = {
        line.split()[0]: line.split()[1]
        for line in (root / "split.tsv").read_text().splitlines()
    }
    known = registry.project(set(original.values()))
    panel = registry.project({r["group"] for r in read_json(root / "qm/panel.json")["records"]})
    output = root / "extension"
    output.mkdir(exist_ok=True)
    dest = output / "census.tsv"
    if dest.exists():
        raise FileExistsError(dest)
    seen = set(original)
    values = Counter()
    groups = {}
    errors = {}
    with (
        args.index.open() as raw,
        multiprocessing.get_context("fork").Pool(args.workers) as pool,
        dest.with_suffix(".tmp").open("w") as writer,
    ):
        index = csv.DictReader(raw)
        if set(original) != {row["uuid"] for row in itertools.islice(index, 70000)}:
            raise ValueError("Unexpected prefix")
        batches = itertools.batched(
            ((r["uuid"], r["mapped_isomeric_smiles"]) for r in index), 512
        )
        for block in pool.imap(parse, batches):
            for uid, group, *fields in block:
                if uid in seen:
                    raise ValueError("Duplicate UUID")
                seen.add(uid)
                if group is None:
                    errors[uid] = fields[0]
                    continue
                part = registry.partition(group, known, panel)
                if groups.setdefault(group, part) != part:
                    raise ValueError("Inconsistent assignment")
                net, n, e = fields
                sign = "neutral" if not net else "positive" if net > 0 else "negative"
                values[f"{part}/{sign}"] += 1
                print(uid, group, part, net, n, e, sep="\t", file=writer)
            if (len(seen) - 70000) % 51200 == 0:
                print(len(seen), dict(values), flush=True)
    if errors or len(seen) != 430906 or sum(values.values()) != 360906:
        raise ValueError(
            f"Incomplete shard. Rejections: {len(errors)}, first: {list(errors)[:3]}"
        )
    dest.with_suffix(".tmp").rename(dest)
    report = dict(
        files=sha(dest),
        original=SPLIT,
        panel=PANEL,
        index=sha(args.index),
        molpy=mp.__version__,
        scaffold_index=registry.INDEX,
        extension=sha(Path(mp._core.__file__)),
        chemistry=sha(Path(chemistry.__file__)),
        code=sha(Path(__file__)),
        counts=dict(values),
        groups=dict(Counter(groups.values())),
        rejected=len(errors),
    )
    save_json(report, output / "census.json")
    save_json(errors, output / "rejected.json")
    print(report)


if __name__ == "__main__":
    main()
