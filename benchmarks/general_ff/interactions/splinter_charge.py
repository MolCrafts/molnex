"""Freeze charge tables before reading Splinter dimer geometries and energies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from chemistry import features, mapped_mol
from predict import graph, predict
from reference import COULOMB
from routed.message import ARMS
from routed.review_routes import frozen
from routed.shards import read as subset
from splinter_prepare import TEMPLATES, digest, load, save
from splinter_score import MODELS


def make(row, models, subsets):
    n = len(row["z"])
    if row["single"]:
        return {key: [float(row["net"])] for key in MODELS}, 0.0
    g = graph(row["z"], features(mapped_mol(row["smiles"])))
    xyz = torch.as_tensor(row["x"], dtype=torch.double)
    out = {}
    for arm in ("b5x", "b5all"):
        for mode, term in (("direct", "direct"), ("project_body", "body")):
            q, _ = predict(models[arm], g, xyz, mode)
            out[arm + "_" + term] = q.tolist()
    error = 0.0
    for arm in ARMS:
        net = subsets[arm]
        q, _ = predict(net, g, xyz, "direct")
        ref = models[arm](g)
        torch.testing.assert_close(q, ref, rtol=0, atol=1e-10)
        error = max(error, float((q - ref).abs().max()))
        out[arm] = q.tolist()
    values = np.array([out[k] for k in MODELS])
    if values.shape != (len(MODELS), n) or not np.isfinite(values).all():
        raise ValueError("Invalid charge table")
    return out, error


@torch.inference_mode()
def freeze(root):
    folder = root / "interaction"
    source = load(folder / "templates.json", TEMPLATES)
    if digest(root / "training.json") != source["split"]:
        raise ValueError("Incorrect monomer overlap audit")
    models, weights = frozen(root)
    all_mols = source["monomers"]
    elements = sorted(
        {z for rows in all_mols.values() for r in rows.values() if not r["single"] for z in r["z"]}
    )
    subsets = {}
    selected = {}
    for arm in ARMS:
        net, info = subset(root / "shards" / arm, elements)
        if info["source"] != weights[arm]:
            raise ValueError("Wrong model shards")
        subsets[arm] = net
        selected[arm] = info
    charges = {}
    maximum = drift = 0.0
    for side, items in all_mols.items():
        out = {}
        for key, row in items.items():
            tables, diff = make(row, models, subsets)
            maximum = max(maximum, diff)
            drift = max(drift, max(abs(sum(v) - row["net"]) for v in tables.values()))
            out[key] = tables
        print("completed", side, len(out), maximum, drift, flush=True)
        charges[side] = out
    if maximum > 1e-10 or drift > 1e-10:
        raise ValueError("Charge verification failure")
    result = dict(
        weights=weights,
        source=TEMPLATES,
        elements=elements,
        subset=selected,
        coulomb=COULOMB,
        drift=drift,
        parity=maximum,
        tables=charges,
        methods=MODELS,
        code=digest(Path(__file__)),
    )
    save(result, folder / "analysis/charges.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="The parent 10 experiment")
    args = p.parse_args()
    torch.set_num_threads(1)
    freeze(args.root)
