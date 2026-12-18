"""Join every original holdout UUID to its topology, without looking at any model."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path

from audit_charges import rows
from census_all import existing, inventory
from chemistry import mapped_mol
from large_data import COUNT, inputs, verified
from packed import sha
from train import read_json, save_json

TOTAL = 643430
SCAFFOLDS = 120830


def write(root):
    split = inputs(root)
    dest = root / "coverage"
    dest.mkdir(exist_ok=True)
    out = dest / "manifest.json"
    if out.exists():
        raise FileExistsError(out)
    known, blocked, _ = existing(root)
    qm = blocked | {r["group"] for r in read_json(root / "external/selection.json")["records"]}
    historical = {
        line.split()[0]
        for line in (root / "split.tsv").read_text().splitlines()
        if line.split()[2] == "1"
    }
    all_ids = set()
    groups = set()
    intersection = set()
    totals = Counter()
    digests = {}
    counts = []
    ordering = hashlib.sha256()
    for i, spec in enumerate(inventory(root)):
        entries = {uid: (g, net) for uid, g, train, net in rows(root, i, split) if not train}
        lengths = {}
        paths = (
            [root / "split.tsv", root / "extension/census.tsv"]
            if i == 0
            else [root / f"census/{i}/census.tsv"]
        )
        for path in paths:
            with path.open() as file:
                for line in file:
                    uid, g, _, q, n, *tail = line.split()
                    if uid in entries:
                        if entries[uid] != (g, int(q)):
                            raise ValueError("Label join failed")
                        lengths[uid] = (int(n), int(tail[0]) if tail else None)
        index = verified(root / f"source/mbis-{i}", "index.csv", spec["index_sha256"])
        part = dest / f"{i}.tsv.gz"
        count = 0
        with index.open() as raw, gzip.open(part, "wt", compresslevel=3) as f:
            for item in csv.DictReader(raw):
                uid = item["uuid"]
                if uid not in entries:
                    continue
                g, net = entries.pop(uid)
                if uid in all_ids or (g not in blocked and int(g[:8], 16) / 2**32 < 0.8):
                    raise ValueError("Duplicate ID or training example")
                smiles = item["mapped_isomeric_smiles"]
                n, e = lengths[uid]
                if e is None:
                    e = mapped_mol(smiles).n_bonds
                if uid in historical:
                    tag = "historic"
                elif i == 0:
                    tag = "other0"
                elif g in known:
                    tag = "seen_in_0"
                else:
                    tag = "absent_from_0"
                if g in qm:
                    intersection.add(g)
                sign = "+" if net > 0 else "-" if net < 0 else "0"
                totals["sign/" + sign] += 1
                totals[tag] += 1
                totals["qm_scaffold"] += int(g in qm)
                print(uid, smiles, g, net, n, e, tag, int(g in qm), sep="\t", file=f)
                all_ids.add(uid)
                groups.add(g)
                ordering.update((uid + "\n").encode())
                count += 1
        if entries or count != sum(
            v for k, v in split["shards"][str(i)].items() if k.startswith("excluded/")
        ):
            raise ValueError(f"Incomplete holdout {i}")
        digests[str(i)] = sha(part)
        counts.append(count)
        print("coverage", i, count, flush=True)
    if (
        len(all_ids) != TOTAL
        or len(groups) != SCAFFOLDS
        or intersection != qm
        or totals["historic"] != 14450
        or totals["sign/0"] != 544559
        or totals["sign/+"] != 58230
        or totals["sign/-"] != 40641
        or len(all_ids) + COUNT + 1 != split["unique_uuids"]
    ):
        raise ValueError((len(groups), len(all_ids), len(intersection), totals))
    data = dict(
        molecules=len(all_ids),
        scaffolds=len(groups),
        qm_scaffolds=len(qm),
        counts=counts,
        parts=digests,
        order=ordering.hexdigest(),
        strata=dict(totals),
        selection=sha(root / "split-all.json"),
        code=sha(Path(__file__)),
    )
    save_json(data, out)
    print(sha(out), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    write(p.parse_args().root.resolve())
