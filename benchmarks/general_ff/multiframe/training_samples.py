"""Replay R1 training order and exclusions, then make a disjoint development split."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import molpy as mp
import numpy as np
from census_all import inventory

import scaffold_registry as registry
from medium.cache import TRAINING
from medium.medium_panel import stratum
from medium.validate_reference import checked, digest, read
from multiframe.samples import NETS, attach, distinct, identity, paired, rank, write
from production.freeze import screened
from train import save_json

EVIDENCE = "36dadc0483af35fdcf2991145fcad086e8fa586462d66e4baefed3eeacea8eff"
PROTOCOL = "061a1550cb09950ea137d898fd1ea78fb47f1a585f8313742acd8098b445bfdd"


def index(root):
    plan = read(checked(root / "evidence/dataset.json", EVIDENCE))
    folder = root / "resident"
    desc = read(checked(folder / "manifest.json", plan["stage"]))["fields"]
    arrays = {}
    for k in ("train", "held", "net", "sizes"):
        f = desc[k]
        path = checked(folder / (k + ".bin"), f["sha256"])
        arrays[k] = np.memmap(path, mode="r", dtype=f["dtype"], shape=tuple(f["shape"]))
    active = screened(SimpleNamespace(**arrays), plan)
    ok = np.zeros(len(arrays["sizes"]), bool)
    ok[active] = True
    return arrays, ok


def shortlist(root):
    table, active = index(root)
    run = read(checked(root / "training.json", TRAINING))
    split = read(checked(root / "split-all.json", run["split"]))
    corpus = read(checked(root / "census/manifest.json", split["census"]))
    offset = sum(v for k, v in split["shards"]["0"].items() if k.startswith("train/")) + len(
        table["held"]
    )
    pools = defaultdict(list)
    audits = {}
    for i in range(1, 8):
        idx = str(i)
        folder = root / "census" / idx
        case = read(checked(folder / "manifest.json", corpus["shards"][idx]))
        audit = read(checked(root / f"charge-audit/{idx}.json", run["audits"][idx]))
        invalid = {r["uid"] for r in audit["issues"] if r["train"]}
        h = hashlib.sha256()
        pos = offset
        with checked(folder / "census.tsv", case["files"]).open() as f:
            for line in f:
                uid, key, part, q, n, b, heavy, _ = line.split()
                if part != "train" or uid in invalid:
                    continue
                if int(key[:8], 16) / 2**32 >= 0.8:
                    raise ValueError("Training hash mismatch")
                h.update((uid + "\n").encode())
                net, n, nb = int(q), int(n), int(b)
                if not (
                    table["sizes"][pos, 0] == n
                    and table["sizes"][pos, 1] == nb
                    and table["net"][pos] == net
                    and table["train"][pos - len(table["held"])] == pos
                ):
                    raise ValueError((pos, uid))
                if active[pos] and stratum(net, n, int(heavy)) == f"medium_{net}":
                    pools[net].append((rank("fit", uid), uid, key, i, pos, n, nb))
                pos += 1
        if h.hexdigest() != audit["order"] or pos - offset != audit["retained"]:
            raise ValueError(idx)
        audits[i] = dict(start=offset, stop=pos, order=h.hexdigest(), pool=case["files"])
        offset = pos
    if offset != len(active):
        raise ValueError("Incomplete replay")
    chosen = choose(pools, 1408)
    print("verified", offset, dict((k, len(v)) for k, v in pools.items()), len(chosen), flush=True)
    return chosen, audits


def choose(pools, per_charge):
    """Draw from R1 order, keeping each unambiguous MolPy scaffold only once."""
    chosen = {}
    groups = set()
    for net in NETS:
        nrows = 0
        for _, uid, key, i, pos, n, nb in sorted(pools[net]):
            native = registry.eligible(key, registry.FIT)
            if native is None or native in groups:
                continue
            groups.add(native)
            chosen[uid] = (key, net, i, pos, n, nb)
            nrows += 1
            if nrows == per_charge:
                break
        if nrows != per_charge:
            raise ValueError((net, nrows))
    if len(chosen) != len(groups):
        raise ValueError("Duplicate training molecule")
    return chosen


def recover(item):
    root, number, source, subset = item
    file = root / "source" / f"mbis-{number}/index.csv"
    found = {}
    with checked(file, source["index_sha256"]).open() as f:
        for row in csv.DictReader(f):
            uid = row["uuid"]
            if uid not in subset:
                continue
            key, net, i, pos, n, nb = subset[uid]
            if i != number or uid in found or row["h5_file"] != source["hdf5"]:
                raise ValueError(uid)
            info = identity(uid, row["mapped_isomeric_smiles"], key, net, i, "train", n, nb)
            found[uid] = dict(info, resident=pos)
    if set(found) != set(subset):
        raise ValueError("Missing SMILES")
    return found


def prepare(a):
    checked(a.root / "evidence/training.md", PROTOCOL)
    chosen, audits = shortlist(a.run)
    source = inventory(a.run)
    tasks = [
        (a.run, i, source[i], {uid: m for uid, m in chosen.items() if m[2] == i})
        for i in range(1, 8)
    ]
    by_uid = {}
    with ThreadPoolExecutor(4) as pool:
        for part in pool.map(recover, tasks):
            by_uid.update(part)
    rows = [by_uid[k] for k in chosen]
    attach(rows, a.source)
    for r in rows:
        x = np.asarray(r["x"])
        i, j = np.asarray(r["graph"]["pairs"]).T
        d = mp.Box(mp.core.Cell.undefined()).distances(x[i], x[j])
        if d.min() < 0.4 or d.max() > 4:
            raise ValueError(r["uid"])
    results = distinct(rows, 14)
    second = paired(rows, results, 768)
    used = {r["uid"] for r in second}
    dev = set()
    for net in NETS:
        ids = sorted(
            [r["uid"] for r in second if r["net"] == net], key=lambda uid: rank("dev", uid)
        )
        dev.update(ids[:128])
    if len(dev) != 384 or len(used) <= len(dev):
        raise ValueError("Insufficient pairs")
    main = [r for r in rows if r["uid"] in used]
    for r in main + second:
        r["split"] = "dev" if r["uid"] in dev else "fit"
    print("split", Counter((r["split"], r["net"]) for r in main), flush=True)
    roster = dict(
        protocol=PROTOCOL,
        plan=EVIDENCE,
        scaffold_index=registry.INDEX,
        audits=audits,
        chosen=chosen,
        results=results,
        selected=[r["uid"] for r in main],
        development=sorted(dev),
        program=digest(Path(__file__)),
    )
    save_json(roster, a.root / "evidence/selection.json")
    receipt = digest(a.root / "evidence/selection.json")
    primary = write(a.root, "independent", dict(selection=receipt), main)
    write(a.root, "alternate", dict(selection=receipt, primary=primary), second, primary=primary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "run", "source"):
        p.add_argument(name, type=Path)
    prepare(p.parse_args())
