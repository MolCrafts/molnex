"""Additional same-source MBIS diagnostics for all held ions past the initial 70k."""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import multiprocessing
from pathlib import Path

import h5py
import numpy as np
import torch

from density_report import verify_file
from ion_model import PARENT
from packed import sha
from predict import laboratory, load_model, project
from projection_report import measure
from report import compare, paired, summarize
from train import save_json
from unseen import select, source_table

MODELS = {}


def neutral(root):
    records = [r.split() for r in (root / "split.tsv").read_text().splitlines()]
    ids = np.array([i for i, r in enumerate(records) if r[2] == "1"])
    mask = np.repeat([records[i][3] == "0" for i in ids], [int(records[i][4]) for i in ids])
    base, net = [verify_file(root / "runs" / arm, ids)["tables"] for arm in ("b5x", "b6")]
    diff = {}
    for k, v in base.items():
        diff[k] = float((v[mask] - net[k][mask]).abs().max())
        if diff[k] > 1e-10:
            raise ValueError("Changed neutral table")
    return dict(
        molecules=sum(records[i][3] == "0" for i in ids),
        atoms=int(mask.sum()),
        max_absolute_error=diff,
    )


def choose(root, index, h5):
    untouched = select(root, index, h5)
    ids = {r[0] for r in untouched if r[3]}
    old = {
        r.split()[1] for r in (root / "split.tsv").read_text().splitlines() if r.split()[2] == "1"
    }
    output = []
    with index.open() as f, (root / "extension/census.tsv").open() as rows:
        for row, line in zip(itertools.islice(csv.DictReader(f), 70000, None), rows, strict=True):
            uid, group, mark, net, n, e = line.split()
            if mark not in ("new_held", "known_held") or not int(net):
                continue
            if int(group[:8], 16) / 2**32 < 0.8 or uid != row["uuid"]:
                raise ValueError("Wrong split")
            if (mark == "known_held") != (group in old):
                raise ValueError("Broken grouping")
            output.append(
                (mark, (uid, row["mapped_isomeric_smiles"], group, int(net), int(n), int(e)))
            )
    if len(output) != 11532 or {r[0] for tag, r in output if tag == "new_held"} != ids:
        raise ValueError("Missing ions")
    return output


@torch.no_grad()
def batch(task):
    h5, rows = task
    output = []
    with h5py.File(h5) as f:
        for tag, r in rows:
            uid, _, group, net, n, _ = r
            g, x, _, q, src, _ = source_table(r, f)
            predictions = {}
            choices = {}
            errors = {}
            for arm, model in MODELS.items():
                pred = model(g)
                if (pred["charge"].sum() - net).abs() > 1e-10 or pred["valence"].min() <= 0:
                    raise ValueError("Invalid prediction")
                params = laboratory(pred, g, x)
                predictions[arm] = pred["charge"], params
                choices[arm + "_body"] = project(g, x, pred["charge"], params, body=True)[0]
                errors[arm] = float((q - pred["charge"]).square().mean().sqrt())
            scores = measure(x, g["z"], g["equivalent"], net, src, q, choices, predictions)
            output.append(
                dict(uid=uid, group=group, net=net, n=n, split=tag, scores=scores, charge=errors)
            )
    return output


def aggregate(rows):
    groups = np.array([r["group"] for r in rows])
    nets = np.array([r["net"] for r in rows])
    raw = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    out = compare(raw, groups, nets)
    for key, mask in (("all", nets != 0), ("positive", nets > 0), ("negative", nets < 0)):
        out[key]["b6_minus_b5x"] = {
            s: paired((raw["b6_" + s] - raw["b5x_" + s])[mask], groups[mask])
            for s in ("body", "direct", "full", "project")
        }
        out[key]["q_rmse"] = summarize(
            np.array([[r["charge"][k] for k in ("b5x", "b6")] for r in rows])[mask]
        )
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("index", type=Path)
    cli.add_argument("h5", type=Path)
    cli.add_argument("--workers", type=int, default=12)
    a = cli.parse_args()
    torch.set_num_threads(1)
    rows = choose(a.root, a.index, a.h5)
    digests = {}
    for arm in ("b5x", "b6"):
        path = a.root / "runs" / arm / "model.pt"
        MODELS[arm] = load_model(path)[0]
        digests[arm] = sha(path)
    if digests["b5x"] != PARENT:
        raise ValueError("Changed frozen checkpoint")
    MODELS["b6"].assert_parent(MODELS["b5x"].state_dict())
    out = dict(
        columns=["esp_1.6", "dipole_D", "esp_2.0"],
        models=digests,
        neutral=neutral(a.root),
        q_columns=["b5x", "b6"],
    )
    print(out["neutral"], flush=True)
    results = []
    tasks = ((a.h5, sub) for sub in itertools.batched(rows, 32))
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for i, sub in enumerate(pool.imap(batch, tasks)):
            results.extend(sub)
            if i % 50 == 0:
                print("Evaluated", len(results), flush=True)
    if [r["uid"] for r in results] != [r[0] for _, r in rows]:
        raise ValueError("Misordered records")
    # A second implementation path must match the previously frozen scores.
    with gzip.open(a.root / "unseen.jsonl.gz", "rt") as records:
        previous = {r["uid"]: r["scores"] for r in map(json.loads, records) if r["net"]}
    for row in results:
        if row["split"] == "new_held":
            for k in ("b5x_body", "b5x_full", "mbis"):
                np.testing.assert_allclose(
                    row["scores"][k], previous[row["uid"]][k], rtol=0, atol=1e-9
                )
    for mark in ("new_held", "known_held", "total"):
        out[mark] = aggregate([r for r in results if mark == "total" or r["split"] == mark])
        print(mark, {k: v["mean"][:2] for k, v in out[mark]["all"]["metrics"].items()}, flush=True)
    path = a.root / "ion_held.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for row in results:
            print(json.dumps(row, allow_nan=False), file=f)
    out["records"] = sha(path)
    save_json(out, a.root / "ion_held.json")


if __name__ == "__main__":
    main()
