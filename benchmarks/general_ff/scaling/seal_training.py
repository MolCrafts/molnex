"""Seal the audited MolPy training tensors without borrowing historical weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import native_split as native
from audit_charges import NATIVE_SPLIT_ALL
from census_all import inventory
from large_data import PANEL_ALL, native_inputs, partition, verified
from mbis import CHARGE_LIMIT, MOMENT_LIMIT
from packed import NATIVE_CACHE, sha
from permanent import NATIVE_DENSITY
from train import read_json, save_json
from train_expanded import EXTRA, TRAIN_COUNT


def seal(root):
    dest = root / "training.json"
    if dest.exists():
        raise FileExistsError(dest)
    split = native_inputs(root)
    parent = read_json(verified(root, "cache/manifest.json", NATIVE_CACHE))
    density = read_json(verified(root, "density/manifest.json", NATIVE_DENSITY))
    extra = read_json(verified(root, "extra/manifest.json", EXTRA))
    prior = density["elements"]
    for folder, book in (("cache", parent), ("density", density), ("extra", extra)):
        for name, digest in book["blocks"].items():
            verified(root / folder, name, digest)
    parts = {}
    errors = []
    label_errors = []
    totals = dict.fromkeys(("atoms", "edges", "bytes"), 0)
    for i, spec in enumerate(inventory(root)):
        key = str(i)
        path = root / "source" / f"mbis-{i}"
        native.source(root, i, path)
        _, _, summary = native.catalogue(root, i, path / "index.csv")
        audit = read_json(verified(root, f"charge-audit/{key}.json", split["audits"][key]))
        label_errors.append(audit["max_errors"])
        if i == 0:
            if audit["retained"] != TRAIN_COUNT or parent["extension"] != extra["extension"]:
                raise ValueError("Wrong MolPy parent")
            n = TRAIN_COUNT
            atoms, edges = audit["atoms"], audit["edges"]
            continue
        token = sha(root / "partitions" / key / "manifest.json")
        directory, book, _ = partition(root, i, split, token)
        if (
            book["source"] != spec
            or book["census"] != summary["files"]
            or book["extension"] != parent["extension"]
            or any(prior[z]["slots"] != s for z, s in book["slots"].items())
            or sum(verified(directory, f, d).stat().st_size for f, d in book["blocks"].items())
            != book["bytes"]
        ):
            raise ValueError(f"Wrong manifest {i}")
        parts[key] = token
        errors.append(book["errors"])
        n += book["count"]
        for field in totals:
            totals[field] += book[field]
        print("sealed", i, n, flush=True)
    maximum = np.max(label_errors, axis=0)
    if (
        n != native.COUNT
        or not np.isfinite(maximum).all()
        or maximum[0] > CHARGE_LIMIT
        or max(maximum[1:]) > MOMENT_LIMIT
        or not np.isfinite(errors).all()
        or np.any(np.max(errors, axis=0) > maximum)
    ):
        raise ValueError("Incomplete or invalid training data")
    data = dict(
        split=NATIVE_SPLIT_ALL,
        panel=PANEL_ALL,
        parent=EXTRA,
        extension=parent["extension"],
        registry=split["registry"],
        parts=parts,
        count=n,
        audits=split["audits"],
        counts={k: v for k, v in split["totals"].items() if k.startswith("train/")},
        filtered=split["filtered"],
        atoms=atoms + totals["atoms"],
        edges=edges + totals["edges"],
        extra=totals,
        physical_max=maximum.tolist(),
        code=sha(Path(__file__)),
    )
    save_json(data, dest)
    (root / "training.sha256").write_text(sha(dest) + "  training.json\n")
    print(sha(dest), data, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    seal(parser.parse_args().root.resolve())
