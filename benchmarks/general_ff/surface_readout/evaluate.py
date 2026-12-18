"""Inspect the declared thresholds without retuning against a known evaluation panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from molecular_anchor import data, graph
from molecular_anchor import evaluate as old
from molecular_anchor import fit as ancient
from molecular_anchor import pairs as previous
from native_quadrupole import evaluate as physics
from split_readout import predict
from surface_readout import fit, grid, pairs, surface
from symmetry_filter import evaluate as robust
from symmetry_filter import stability

PIN = "6ea4599297ec69dad951d90fc1a98f4268e60ba84a87a24f233c5b4de6749d52"
LOCK = "8d57d559a4c1967d85c3d39e9b7d2b0a10206ef60fd58c9d84bf8710aa810ec2"
SMOOTH = "f16c4dfaa79ce7d7b3dd84d0c9105313b747a1bf8e7970281490b2548025c8fb"
GRIDS = dict(
    fit=fit.SUPERVISION,
    dev="070f985dc46b33b1d11e4b342aa4a7f5d21b725e31a9f17cbd6365a86134cf93",
    confirm="9227959f7f710b29b604ae3092bc046a71a5ccc52336f36d61927f89305eff08",
)


def signature():
    return dict(
        study=c.digest(__file__),
        model=PIN,
        analysis=c.digest(surface.__file__),
        input=pairs.signature(PIN),
        pairs=LOCK,
        grids=GRIDS,
        bounded=SMOOTH,
    )


def inspect_grid(a):
    model, _, stats = fit.locked(a.root, PIN)
    baseline, _, _ = ancient.lock(a.anchors, old.PIN)
    bounded = stability.locked(a.stable, robust.STABLE)
    sources, _, _ = data.load(a.anchors, a.contacts, a.prior)
    index = c.read(a.anchors / "records/graphs.json", data.GRAPHS)["index"]
    scale = np.asarray(model["train"]["JF"]["scale"])
    out = {}
    summaries = {}
    for phase in graph.COUNT:
        tags = [k for k, r in index.items() if r["phase"] == phase]
        targets = old.label(a.anchors, phase, tags)["targets"]
        samples = grid.load(a.root, phase, GRIDS[phase], tags, None if phase == "fit" else PIN)
        for j, tag in enumerate(tags):
            item = sources[tag]
            sm = data.build(item, stats)
            result, observed, size = surface.rows(
                item,
                sm,
                model["tables"][tag],
                baseline["tables"][tag],
                bounded[tag],
                samples[tag],
                targets[tag],
                scale,
            )
            out[tag] = dict(phase=phase, methods=result, observability=observed, teacher=size)
            if (j + 1) % 64 == 0:
                print(phase, j + 1, flush=True)
        s = surface.summary([out[tag] for tag in tags])
        summaries[phase] = s
        for name, v in s["methods"].items():
            print(
                phase,
                name,
                np.round(
                    [
                        v[k]["mean"]
                        for k in (
                            "dipole",
                            "quadrupole",
                            "near_v",
                            "near_e",
                            "middle_v",
                            "middle_e",
                            "far_v",
                            "far_e",
                        )
                    ],
                    5,
                ),
                flush=True,
            )
    return summaries, out


def inspect_pairs(a):
    origin = pairs.locked(a.root, PIN, LOCK)
    earlier = previous.locked(a.anchors, old.PIN, old.LOCK)
    bounded = robust.locked(a.stable, SMOOTH)
    summary = {}
    for phase, total in previous.COUNTS.items():
        _, ids, _ = predict.sealed(a.history, physics.PRIOR, phase)
        target, token = old.targets(a, phase, ids)
        raw = {}
        for k in surface.CANDIDATES:
            source = origin if k in pairs.MODES else bounded if k == "smooth" else earlier
            raw[k] = source[phase + "_" + k]
        methods = {k: old.report(v, raw["parent"], target) for k, v in raw.items()}
        summary[phase] = dict(pairs=total, frames=len(target), methods=methods, label=token)
        for key in ("parent", "F", "JF"):
            r = methods[key]
            print(phase, key, r["qm"]["mae"], r["atom_peak"]["maximum"], flush=True)
    return summary


def gates(local, paired, mode):
    details = {}
    for phase in previous.COUNTS:
        m = local[phase]["methods"]
        q = paired[phase]["methods"]
        for base in ("parent", "reduced"):
            middle = [m[mode][k]["mean"] / m[base][k]["mean"] for k in ("middle_v", "middle_e")]
            j = np.asarray(q[mode]["qm"]["mae"]) / q[base]["qm"]["mae"]
            details[f"{phase}_{base}"] = dict(
                grid=middle,
                interaction=j.tolist(),
                passed=bool(max(middle) <= 0.90 and j.max() < 1.1),
            )
    return dict(details=details, numerical=all(r["passed"] for r in details.values()))


def run(a):
    require(all(len(t) == 64 for t in GRIDS.values()), "Unsealed labels")
    local, records = inspect_grid(a)
    paired = inspect_pairs(a)
    gateset = {k: gates(local, paired, k) for k in ("F", "JF")}
    print("thresholds", gateset)
    d = c.save(a.root / "records/scores.json", records)
    print(
        c.save(
            a.root / "records/evaluation.json",
            dict(signature=signature(), scores=d, source=local, paired=paired, gates=gateset),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "anchors",
        "contacts",
        "prior",
        "stable",
        "history",
        "previous",
        "forces",
        "joint",
    ):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(p.parse_args())
