"""Reconstruct all cached graphs from the signed source index and verify assignments."""

import argparse
import csv
import itertools
import multiprocessing
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import scaffold_audit as audit
import scaffold_registry as registry
from chemistry import features, group_key, mapped_mol
from packed import NATIVE_CACHE, REPLAY_CACHE, sha
from train import CACHE, PANEL, SPLIT, read_json, save_json


def verify(batch):
    path, digest, records = batch
    audit.checked(path, digest)
    block = torch.load(path, map_location="cpu", weights_only=True)
    atoms = edges = 0
    lines = []
    for i, (uid, smiles, native, group, held, charge, size) in enumerate(records):
        if uid != block["uid"][i]:
            raise ValueError(f"Unexpected index {uid} {block['uid'][i]}")
        m = mapped_mol(smiles)
        graph = features(m)
        if group_key(m) != native:
            raise ValueError((uid, "scaffold"))
        n, e = m.n_atoms, m.n_bonds
        net = int(graph["formal"].sum())
        expected = [group, held, n, e, net]
        found = [block["group"][i], *[int(block[k][i]) for k in ("holdout", "n", "e", "net")]]
        if expected != found or (charge, size) != (net, n):
            raise ValueError((uid, expected, found))
        for key, value in graph.items():
            start = edges if key in ("edge", "pairs") else atoms
            if not np.array_equal(value, block[key][start : start + len(value)].numpy()):
                raise ValueError((uid, key))
        lines.append(f"{uid}\t{group}\t{held}\t{net}\t{n}\n")
        atoms += n
        edges += e
    if (
        len(lines) != len(block["uid"])
        or atoms != len(block["node"])
        or edges != len(block["edge"])
    ):
        raise ValueError("Incorrect offset")
    return lines


def selected(index, split, clean):
    with index.open() as f, split.open(encoding="ascii") as labels:
        population = itertools.islice(csv.DictReader(f), 70000)
        for row, line in zip(population, labels, strict=True):
            uid, key, flag, net, n = line.split()
            held = int(int(key[:8], 16) / 2**32 >= 0.8)
            if uid != row["uuid"] or str(held) != flag:
                raise ValueError(f"Index or historical role mismatch at {uid}")
            native = registry.native(key)
            if clean and not registry.separate(key, registry.HELD if held else registry.FIT):
                continue
            yield (
                uid,
                row["mapped_isomeric_smiles"],
                native,
                native if clean else key,
                held,
                int(net),
                int(n),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cache = args.cache or args.root / "cache"
    fingerprint = sha(cache / "manifest.json")
    if fingerprint not in (CACHE, NATIVE_CACHE, REPLAY_CACHE):
        raise ValueError("Stale dataset")
    clean = fingerprint == NATIVE_CACHE
    blocks = read_json(cache / "manifest.json")["blocks"]
    lock = audit.book(args.root / "split-check.json", audit.FIRST)
    split = audit.checked(args.root / "split.tsv", SPLIT)
    index = audit.checked(args.index, lock["index"])
    panel = audit.book(args.root / "qm/panel.json", PANEL)
    items = list(selected(index, split, clean))
    count = 62170 if clean else 70000
    if len(items) != count or len({r[0] for r in items}) != count:
        raise ValueError("Missing or duplicate IDs")
    jobs = []
    start = 0
    for name, digest in blocks.items():
        path = audit.checked(cache / name, digest)
        size = len(torch.load(path, map_location="cpu", weights_only=True)["uid"])
        jobs.append((path, digest, items[start : start + size]))
        start += size
    if start != count:
        raise ValueError("Wrong index")
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        lines = list(itertools.chain.from_iterable(pool.imap(verify, jobs)))
    sets = [set(), set()]
    for line in lines:
        uid, group, held, _, _ = line.split()
        sets[int(held)].add(group)
    groups = {r["group"] for r in panel["records"]}
    native_panel = registry.project(groups)
    fit, held = sets if clean else map(registry.project, sets)
    overlaps = [len(fit & native_panel), len(held & native_panel)]
    if len(groups) != 54 or len(native_panel) != 54 or sets[0] & sets[1]:
        raise ValueError("Shared scaffold or incomplete panel")
    if clean and any(overlaps) or not clean and any(x & groups for x in sets):
        raise ValueError("Panel contamination")
    dest = args.root / "split-molpy.tsv" if clean else split
    if dest.exists() and dest.read_text() != "".join(lines):
        raise ValueError("Split differs from the original")
    if not dest.exists():
        dest.write_text("".join(lines), encoding="ascii")
    result = dict(
        cache=fingerprint,
        index=lock["index"],
        original=SPLIT,
        split=sha(dest),
        molpy=mp.__version__,
        registry=registry.INDEX,
        extension=sha(Path(mp._core.__file__)),
        molecules=len(lines),
        scaffolds=[len(s) for s in sets],
        overlap=0,
        panel=PANEL,
        extra_scaffolds=len(groups),
        native_scaffolds=[len(fit), len(held)],
        native_overlap=len(fit & held),
        native_panel_overlap=overlaps,
        training_eligible=clean,
    )
    save_json(result, args.root / "split-check-molpy.json")
    print(result)


if __name__ == "__main__":
    main()
