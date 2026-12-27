"""Audit frozen networks on the unused part of the original scaffold split.

The label-substitution controls are strictly diagnostic. No teacher data
enter the inference of either frozen network or the export tool.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import multiprocessing
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
import torch

import scaffold_registry as registry
from chemistry import features, mapped_mol, numbers
from extend_density import CENSUS
from mbis import MbisRecord
from network import group_mean
from packed import sha
from predict import graph, laboratory, load_model, project
from projection_report import measure
from report import paired, summarize
from train import CACHE, PANEL, SPLIT, read_json, save_json

MODELS = {}
FROZEN = dict(
    b5="f529f14b10bec944d46f6d1e7b3b0cb5d3f136049006844561151eab83ab5fab",
    b5x="8b1488f0c6e427ec9216b37b746808acb73829989154f6338dd2c6ee4267f1f2",
)


def select(root, index, path):
    census = root / "extension/census.tsv"
    if (
        sha(census) != CENSUS
        or sha(root / "split.tsv") != SPLIT
        or sha(root / "qm/panel.json") != PANEL
        or sha(root / "cache/manifest.json") != CACHE
        or sha(path) != read_json(root / "cache/manifest.json")["source"]["hdf5_sha256"]
        or sha(index) != read_json(root / "split-check.json")["index"]
    ):
        raise ValueError("Inconsistent data")
    blocked = {t.split()[1] for t in (root / "split.tsv").read_text().splitlines()}
    blocked.update(r["group"] for r in read_json(root / "qm/panel.json")["records"])
    todo = []
    with index.open() as raw, census.open() as lines:
        for row, line in zip(
            itertools.islice(csv.DictReader(raw), 70000, None), lines, strict=True
        ):
            uid, key, part, net, n, e = line.split()
            if uid != row["uuid"]:
                raise ValueError("Index mismatch")
            if part == "new_held":
                if int(key[:8], 16) / 2**32 < 0.8:
                    raise ValueError("Wrong side of the split")
                todo.append((uid, row["mapped_isomeric_smiles"], key, int(net), int(n), int(e)))
            else:
                blocked.add(key)
    groups = {r[2] for r in todo}
    if len(todo) != 31831 or len(groups) != 23923 or groups & blocked:
        raise ValueError("Split overlap or count mismatch")
    return todo


def source_table(row, f):
    uid, smiles, key, net, n, edges = row
    mol = mapped_mol(smiles)
    if not registry.matches(mol, key) or (n, edges) != (mol.n_atoms, mol.n_bonds):
        raise ValueError("Wrong topology")
    density = MbisRecord(f[uid], smiles, numbers(mol), net)
    g = graph(density.z, features(mol))
    if net != int(g["formal"].sum()):
        raise ValueError("Formal charge mismatch")
    src = dict(
        core=torch.from_numpy(density.z.astype(float)),
        shell_population=torch.from_numpy(density.shells.populations),
        shell_inverse_width=torch.from_numpy(density.shells.inverse_widths),
        dipole=torch.from_numpy(density.mu),
        quadrupole=torch.from_numpy(density.theta),
    )
    return g, torch.from_numpy(density.x), density.z, torch.from_numpy(density.q), src, density.rows


def one(row, f):
    uid, _, key, net, n, _ = row
    g, x, z, q, src, shells = source_table(row, f)
    predictions = {}
    drift, minimum = 0.0, float("inf")
    for arm, model in MODELS.items():
        pred = model(g)
        drift = max(drift, abs(float(pred["charge"].sum()) - net))
        minimum = min(minimum, float(pred["valence"].min()))
        predictions[arm] = pred["charge"], laboratory(pred, g, x)
    if drift > 1e-10 or minimum <= 0:
        raise ValueError("Nonphysical prediction")
    v, params = predictions["b5x"]
    prior = q + (net - q.sum()) / len(q)
    predictions["label_radial"] = (
        prior,
        dict(src, dipole=params["dipole"], quadrupole=params["quadrupole"]),
    )
    predictions["label_moments"] = (
        v,
        dict(params, dipole=src["dipole"], quadrupole=src["quadrupole"]),
    )
    # Post-evaluation diagnostics. Preserve the predicted core populations
    # and widths while redistributing the missing electrons in the last shell.
    last = torch.from_numpy(mp.ff.charge.SlaterShells.from_rows(n, shells).counts) - 1
    sites = torch.arange(n)
    tied = group_mean(prior, g["equivalent"], g["count"])
    for name, charge in [("label_charge", prior), ("label_tied_charge", tied)]:
        pop = params["shell_population"].clone()
        pop[sites, last] += v - charge
        if pop[sites, last].min() <= 0:
            raise ValueError("Negative diagnostic population")
        torch.testing.assert_close(g["z"] - pop.sum(1), charge, atol=1e-10, rtol=0)
        predictions[name] = charge, dict(params, shell_population=pop)
    predictions["label_width"] = v, dict(params, shell_inverse_width=src["shell_inverse_width"])
    body, _ = project(g, x, v, params, body=True)
    scores = measure(x, g["z"], g["equivalent"], net, src, q, {"b5x_body": body}, predictions)
    for method in predictions:
        if method.startswith("label_"):
            del scores[method + "_direct"]
    return dict(
        uid=uid,
        group=key,
        net=net,
        n=n,
        heavy=int((z > 1).sum()),
        max_z=int(z.max()),
        drift=drift,
        valence_min=minimum,
        scores=scores,
    )


@torch.no_grad()
def batch(task):
    path, rows = task
    output = []
    with h5py.File(path) as f:
        for row in rows:
            try:
                output.append(one(row, f))
            except Exception as error:
                raise ValueError(f"Failure on {row[0]}") from error
    return output


def contrast(job):
    group, key, x, ids = job
    return group, key, paired(x, ids)


def aggregate(rows, workers):
    group = np.array([r["group"] for r in rows])
    net = np.array([r["net"] for r in rows])
    light = np.array([8 <= r["n"] <= 18 and r["heavy"] <= 10 and r["max_z"] <= 17 for r in rows])
    scores = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Missing reference or prediction")
    out = {}
    jobs = []
    for g, mask in dict(
        all=np.ones(len(net), dtype=bool),
        neutral=net == 0,
        positive=net > 0,
        negative=net < 0,
        plus_one=net == 1,
        minus_one=net == -1,
        multivalent=abs(net) > 1,
        small_neutral=light & (net == 0),
        small_positive=light & (net == 1),
        small_negative=light & (net == -1),
    ).items():
        data = {k: v[mask] for k, v in scores.items()}
        out[g] = dict(
            molecules=int(mask.sum()),
            scaffolds=len(set(group[mask])),
            metrics={k: summarize(v) for k, v in data.items()},
            paired_vs_reference={},
            paired={},
        )
        for k, values in data.items():
            if k != "mbis":
                jobs.append((g, k, values - data["mbis"], group[mask]))
        for category in ("full", "project"):
            a = "b5x_" + category
            for ref in (
                "b5",
                "label_radial",
                "label_moments",
                "label_charge",
                "label_tied_charge",
                "label_width",
            ):
                b = ref + "_" + category
                jobs.append((g, a + "-minus-" + b, data[a] - data[b], group[mask]))
        jobs.append(
            (
                g,
                "b5x_body-minus-b5x_project",
                data["b5x_body"] - data["b5x_project"],
                group[mask],
            )
        )
    with multiprocessing.get_context("fork").Pool(min(workers, 12)) as pool:
        for g, k, delta in pool.imap_unordered(contrast, jobs):
            section = "paired" if "-minus-" in k else "paired_vs_reference"
            out[g][section][k] = delta
    for values in out.values():
        for k in ("paired", "paired_vs_reference"):
            values[k] = dict(sorted(values[k].items()))
    out.update(
        models=FROZEN,
        census=CENSUS,
        columns=["esp_1.6", "dipole_D", "esp_2.0"],
        max_drift=max(r["drift"] for r in rows),
        min_valence=min(r["valence_min"] for r in rows),
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("h5", type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = select(args.root, args.index, args.h5)
    for arm, digest in FROZEN.items():
        file = args.root / "runs" / arm / "model.pt"
        if sha(file) != digest:
            raise ValueError("Changed weights")
        MODELS[arm] = load_model(file)[0]
    tasks = ((args.h5, part) for part in itertools.batched(rows, 64))
    records = []
    print("Selected", len(rows), flush=True)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, chunk in enumerate(pool.imap(batch, tasks)):
            records.extend(chunk)
            if i % 40 == 0:
                print("Evaluated", len(records), flush=True)
    if [r["uid"] for r in records] != [r[0] for r in rows]:
        raise ValueError("Missing results")
    out = args.root / "unseen.jsonl.gz"
    with gzip.open(out, "wt") as fp:
        for record in records:
            print(json.dumps(record, allow_nan=False), file=fp)
    report = aggregate(records, args.workers)
    report["records"] = sha(out)
    save_json(report, args.root / "unseen.json")
    for key in ("all", "neutral", "positive", "negative"):
        print(key, {k: v["mean"][:2] for k, v in report[key]["metrics"].items()})


if __name__ == "__main__":
    main()
