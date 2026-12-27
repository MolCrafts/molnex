"""Freeze R1 and GAFF2 once per graph. Monatomic halides are separate supplementary cases."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from penetration_sites import compact

import chemistry
from chemistry import features, mapped_mol
from compare import amber_tables
from medium.batch import infer
from medium.contact_sites import site
from medium.shards import load
from medium.static_tables import inspect
from nonbonded.identity import digest, save
from nonbonded.sources import SPLIT, inventory, templates
from predict import graph
from reference import ELEMENTS

MANIFEST = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
R1 = "947c9e75c72c30a625ba6c6e38c9866ad2e1bd2708d297131db0487e332b632a"


def assign(a, cat):
    raw = templates(a.root)
    result = {}
    for uid, row in cat.items():
        if not set(row["z"]) <= set(ELEMENTS):
            result[uid] = dict(failed="element")
            continue
        if len(row["z"]) == 1 and row["net"] != -1:
            raise ValueError("This benchmark admits only halide monomers")
        result[uid] = amber_tables.assign(dict(row, x=raw[uid]))
    return dict(
        molpy=mp.__version__,
        parameter_set="gaff2",
        ions="Joung-Cheatham/TIP3P",
        assigner=digest(Path(amber_tables.__file__)),
        tables=result,
    )


@torch.inference_mode()
def predict(a, cat):
    torch.set_num_threads(1)
    model, h = load(a.model / "shards/b8m", ELEMENTS, "joint", expected_hash=MANIFEST)
    if h["source"] != R1:
        raise ValueError("Different release")
    graphlist = []
    result = {}
    ids = []
    for uid, row in cat.items():
        z = row["z"]
        if not set(z) <= set(ELEMENTS):
            result[uid] = dict(failed="element")
            continue
        m = mapped_mol(row["smiles"])
        g = graph(z, features(m))
        if g["pairs"].tolist() != row["bonds"] or chemistry.net_charge(m) != row["net"]:
            raise ValueError(uid)
        ids.append(uid)
        graphlist.append(g)
    count = 0
    drift = err = 0.0
    for graphs, outs in infer(model, graphlist):
        for j, (g, out) in enumerate(zip(graphs, outs, strict=True)):
            uid = ids[count]
            row = cat[uid]
            drift = max(drift, inspect(out, row, g))
            d = out["physical"]
            z = row["z"]
            data = compact(
                z,
                d["charge"].numpy(),
                d["shell_population"].numpy(),
                d["shell_inverse_width"].numpy(),
            )
            data.update(
                effective=out["effective"].tolist(), z=z, net=row["net"], smiles=row["smiles"]
            )
            if not j or j == len(graphs) - 1 or len(z) <= 2:
                exact, dev = site(row, model)
                drift = max(drift, dev)
                for k in ("effective", "core", "q", "pop", "k", "grid"):
                    err = max(err, float(np.max(np.abs(np.asarray(exact[k]) - data[k]))))
            result[uid] = data
            count += 1
    if err > 1e-10 or count != len(ids):
        raise ValueError((count, err))
    print(count, drift, err)
    return dict(
        manifest=MANIFEST, source=R1, max_drift=drift, max_difference=err, tables=result
    )


def main(a):
    _, cat = inventory(a.root)
    data = assign(a, cat) if a.name == "gaff" else predict(a, cat)
    if sorted(cat) != sorted(data["tables"]):
        raise ValueError("Partial coverage")
    print(Counter(str(v.get("failed", "ok"))[:32] for v in data["tables"].values()))
    data.update(input=SPLIT, program=digest(Path(__file__)))
    name = "gaff-molpy" if a.name == "gaff" else a.name
    print(save(a.root / ("records/" + name + ".json"), data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("name", choices=["gaff", "r1"])
    main(p.parse_args())
