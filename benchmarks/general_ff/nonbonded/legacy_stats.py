"""Use the same signed inputs and crossed-fragment resampling as the original gap analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from compare.contact_stats import inputs, intervals, subsets
from nonbonded.identity import digest, read, save
from nonbonded.results import CONTRASTS, MODELS, measure, pair_columns
from nonbonded.scoring import FIELDS, combine
from nonbonded.sealed import LOCK, require

TRANSFER = "66cea9d4eb2f7b66a062209f761a0417f67420d122311650d9a8c73e507c138e"


def load(root, base):
    require(root)
    folder = root / "evaluation/legacy"
    index = read(folder / "index.json", TRANSFER)
    if index["lock"] != LOCK:
        raise ValueError("Changed lock")
    x, ids, desc = inputs(base)
    chunks = []
    for i in range(9):
        file = folder / f"{i}.npz"
        if digest(file) != index["archives"][str(i)]["file"]:
            raise ValueError("Different scores")
        with np.load(file) as f:
            chunks.append({k: f[k] for k in FIELDS})
    data = {k: np.concatenate([v[k] for v in chunks]) for k in FIELDS}
    np.testing.assert_allclose(x["r1_cloud"], data["cp"], atol=1.0e-9, rtol=0)
    d = combine(
        dict(data, pid=ids, total=x["reference"], ff_total=x["ff_total"], pol_total=x["pol_total"])
    )
    return d, x, desc


def crossed(data, desc, mask, row):
    ids = data["pid"][mask]
    kept = np.unique(ids)
    y = data["total"][mask]
    matrix = {k: pair_columns(data[k][mask] - y, ids)[:, :2] for k in MODELS if k in row["metrics"]}
    pairs = [(a, b) for a, b in CONTRASTS if a in matrix and b in matrix]
    diff = np.stack([matrix[a] - matrix[b] for a, b in pairs], 1)
    draws = intervals(diff.reshape(len(kept), -1), [desc[j] for j in kept])
    for j, (a, b) in enumerate(pairs):
        p = row["paired"][a + "-" + b]
        p.update({k: v[:, 2 * j : 2 * j + 2].tolist() for k, v in draws.items()})
    return row


def main(root, base):
    data, x, desc = load(root, base)
    out = {}
    masks = subsets(x)
    for name, mask in masks.items():
        summary = measure(data, mask)
        if name in ("all", "common", "ge2", "lt2", "opt_raw", "neutral", "opposite"):
            summary = crossed(data, desc, mask, summary)
        out[name] = summary
        print(
            name,
            summary["rows"],
            summary["pairs"],
            {
                k: round(r["pair_mae"], 5)
                for k, r in summary["metrics"].items()
                if k in ("static", "mutual", "gaff", "ff_total", "pol_total")
            },
            flush=True,
        )
    print(
        save(
            root / "evaluation/splinter-results.json",
            dict(
                transfer=TRANSFER,
                script=digest(Path(__file__)),
                groups=out,
                seed=137,
                draws=4096,
                columns=["pair_mae", "mean_pair_rmse"],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    args = p.parse_args()
    main(args.root, args.base)
