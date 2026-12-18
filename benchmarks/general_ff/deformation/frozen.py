"""One frozen R1 pass on molecular graphs only. No coordinate input or gradient path."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import chemistry
import scaffold_registry as registry
from chemistry import features, mapped_mol
from deformation import dataset
from field_response.common import require
from medium import batch, shards
from medium.static_tables import charge_checks
from network import group_mean
from nonbonded.identity import digest, save
from permanent_export.topology import R1
from predict import axes_for, graph


def parse(r):
    m = mapped_mol(r["smiles"])
    # The signed multi-frame panels used one minimum cycle basis and a fixed
    # SMILES traversal. This choice matters for equal-length bridges.
    f = features(m, ring_basis="minimum")
    require(
        registry.matches(m, r["group"])
        and [a["atomic_number"] for a in m.atoms] == r["z"]
        and chemistry.net_charge(m) == r["net"]
        and sorted(sorted(v) for v in f["pairs"].tolist()) == sorted(sorted(v) for v in r["bonds"]),
        "Changed graph",
    )
    return graph(r["z"], f)


@torch.inference_mode()
def predict(model, graphs):
    hidden = []
    hook = model.backbone.register_forward_hook(lambda mod, args, y: hidden.append(y))
    try:
        outputs = batch.forward_batch(model, graphs)
    finally:
        hook.remove()
    sizes = [len(g["z"]) for g in graphs]
    require(len(hidden) == 1 and hidden[0].shape == (sum(sizes), 512), "Unexpected hidden state")
    for g, p, h in zip(graphs, outputs, hidden[0].split(sizes), strict=True):
        v = p["physical"]
        # Resonance sites share coefficients even if the input uses one formal resonance form.
        raw = group_mean(h, g["equivalent"], g["count"])
        t = torch.column_stack([v["charge"], v["coefficients"], raw])
        require(
            t.shape == (len(g["z"]), 518) and torch.isfinite(t).all() and t.dtype == torch.double,
            "Unexpected graph output",
        )
        yield t


def grouped(rows, model, cap):
    start = 0
    graphs = [parse(r) for r in rows]
    for block in batch.blocks(graphs, cap):
        out = list(predict(model, block))
        yield start, block, out
        start += len(block)
    require(start == len(rows), "Missing templates")


def run(root, base, cap):
    rows = dataset.inputs(root)
    elements = sorted({v for r in rows for v in r["z"]})
    model, info = shards.load(base / "shards/b8m", elements, "quadrupole", expected_hash=R1)
    cols = {"states": [], "axes": [], "nodes": [], "eq": [], "edges": []}
    examples = set()
    worst = mismatch = 0.0
    for n, (idx, block, out) in enumerate(grouped(rows, model, cap)):
        for j, (g, y) in enumerate(zip(block, out, strict=True)):
            r = rows[idx + j]
            cols["states"].append(y.numpy())
            cols["axes"].append(axes_for(g).numpy())
            cols["nodes"].append(g["node"].numpy())
            cols["eq"].append(g["equivalent"].numpy())
            cols["edges"].append(g["edge"].numpy())
            worst = max(worst, charge_checks(y[:, 0], r, g))
            bucket = (r["split"], r["net"], len(g["z"]) // 16)
            if bucket not in examples:
                examples.add(bucket)
                single = next(predict(model, [g]))
                mismatch = max(mismatch, float((single - y).abs().max()))
        if n % 16 == 0:
            print(n, idx, worst, mismatch, flush=True)
    require(mismatch < 1.0e-9 and worst < 1.0e-10, "Packed vs individual discrepancy")
    path = root / "records/static.npz"
    np.savez(path, **{k: np.concatenate(v) for k, v in cols.items()})
    print(
        save(
            root / "records/static.json",
            dict(
                model=R1,
                roster=dataset.ROSTER,
                program=digest(__file__),
                arrays=digest(path),
                elements=elements,
                parameters=info["retained"],
                graphs=len(rows),
                blocks=n + 1,
                atom_limit=cap,
                compared=len(examples),
                max_diff=mismatch,
                max_charge=worst,
                trainable=0,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--cap", type=int, default=1024)
    a = p.parse_args()
    run(a.root, a.base, a.cap)
