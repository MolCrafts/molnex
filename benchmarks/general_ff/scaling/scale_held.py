"""Evaluate one frozen structure per balanced unseen scaffold against full MBIS."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import h5py
import torch

from census_all import inventory
from large_data import SPLIT_ALL, verified
from packed import sha
from predict import laboratory, project
from projection_report import measure
from scale_report import aggregate, frozen
from train import read_json, save_json
from unseen import source_table

MODELS = {}


def select(root, sources):
    split = read_json(verified(root, "split-all.json", SPLIT_ALL))
    data = read_json(verified(root, "diagnostic.json", split["diagnostic"]))["records"]
    counts = Counter(
        "neutral" if row[4] == 0 else "positive" if row[4] > 0 else "negative" for row in data
    )
    if (
        counts != {k: 4184 for k in ("neutral", "positive", "negative")}
        or {row[0] for row in data} != set(range(1, 8))
        or len({row[3] for row in data}) != len(data)
        or any(int(row[3][:8], 16) / 2**32 < 0.8 for row in data)
    ):
        raise ValueError("Unbalanced or repeated diagnostic panel")
    external = {r["group"] for r in read_json(root / "external/panel.json")["records"]}
    if any(row[3] in external for row in data):
        raise ValueError("Diagnostic and QM overlap")
    paths = {}
    for spec in inventory(root)[1:]:
        i = spec["shard"]
        paths[i] = verified(sources / f"mbis-{i}", spec["hdf5"], spec["hdf5_sha256"])
    return data, paths


@torch.no_grad()
def batch(task):
    path, rows = task
    data = []
    with h5py.File(path) as file:
        for item in rows:
            i, uid, _, group, net, n, _ = item
            g, x, _, q, src, _ = source_table(item[1:], file)
            full = {}
            choices = {}
            errors = {}
            for name, model in MODELS.items():
                pred = model(g)
                if abs(float(pred["charge"].sum()) - net) > 1e-10 or pred["valence"].min() <= 0:
                    raise ValueError(f"Invalid valence or charge {uid}")
                params = laboratory(pred, g, x)
                full[name] = (pred["charge"], params)
                choices[name + "_body"] = project(g, x, pred["charge"], params, body=True)[0]
                errors[name] = float((pred["charge"] - q).square().mean().sqrt())
            scores = measure(x, g["z"], g["equivalent"], net, src, q, choices, full)
            data.append(
                dict(
                    uid=uid,
                    group=group,
                    shard=i,
                    n=n,
                    net=net,
                    band="small" if n <= 18 else "larger",
                    scores=scores,
                    q_rmse=errors,
                )
            )
    return data


def tasks(data, paths):
    for i, rows in itertools.groupby(data, key=lambda r: r[0]):
        for group in itertools.batched(rows, 32):
            yield paths[i], group


def report(root, sources, workers):
    models, files = frozen(root)
    MODELS.update(models)
    targets, paths = select(root, sources)
    rows = []
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for j, items in enumerate(pool.imap(batch, tasks(targets, paths))):
            rows.extend(items)
            if j % 32 == 0:
                print("evaluated", len(rows), flush=True)
    if [row["uid"] for row in rows] != [t[1] for t in targets]:
        raise ValueError("Misordered diagnostics")
    dest = root / "analysis"
    dest.mkdir(exist_ok=True)
    path = dest / "held_records.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=f)
    summary = aggregate(rows, sizes=False)
    out = dict(
        models=files,
        records=sha(path),
        columns=["esp_1.6", "dipole_D", "esp_2.0"],
        diagnostic=sha(root / "diagnostic.json"),
        **summary,
    )
    save_json(out, dest / "held_report.json")
    print(summary["all"]["paired"]["b5all_body-minus-b5x_body"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--sources", type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(1)
    report(args.root, args.sources or args.root / "source", args.workers)
