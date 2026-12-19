"""Compare paired permanent and total fragment forces along three registered contacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from contact_direction import components as op
from field_response import common as c
from field_response.common import require
from medium_contacts import panel
from molecular_anchor import pairs
from native_quadrupole import evaluate as previous
from source_operator import forecast
from split_readout import predict, score

SPEC = "c0f15cd3328d93fc04df10177f77b5172ca302a54b39de6c5ea35433d54c554f"
LOCK = "047c38ecbebbe96b517a6226b3628a0319754f22cc2772ef124d5fa5d792a38b"
PRIOR = "8f6d2ce68c42e438b990e5eb126caac05aeebc26277ddb34b59f24625c3d0a3c"
LEVELS = ("near", "middle", "far")
PAIRS = dict(
    j72="k_parent_J", F="k_F_J", JF="k_JF_J", T="k_T_J", TC="k_T_C", C="k_parent_C", TR="r_TR_C"
)
TOTALS = tuple(p + str(n) for n in (65, 78, 88) for p in ("s", "p"))


def geometry(doc, idx, r):
    xyz = panel.cartesian(doc, r, True)
    z, w = (doc["monomers"][r[k]]["z"] for k in ("left", "right"))
    direction = np.array(r["poses"][2]["shift"]) - np.array(r["poses"][0]["shift"])
    g = op.axes(z, w, xyz[idx], direction)
    pose = r["poses"][idx]
    require(
        abs(g["ratio"] - pose["ratio"]) < 1.0e-9
        and abs(g["minimum"] - pose["nearest"]) < 1.0e-9
        and g["count"] == pose["contacts"],
        "Different distance convention",
    )
    return dict(**g, category=r["category"], face=r["face"])


def phase(a, doc, part, forecasts, prior):
    p, ids, _ = predict.sealed(a.history, previous.PRIOR, part)
    total, j, token = score.targets(
        a.history,
        a.previous,
        a.forces,
        a.joint,
        part,
        ids,
        previous.PRIOR,
        previous.HISTORY if part == "confirm" else None,
    )
    require(token == prior["label"], "Label origin")
    rows = panel.selected(doc, part, pairs.COUNTS[part])
    require(
        [r["key"] for _, r in rows] == ids["keys"].tolist()
        and [[r["left"], r["right"]] for _, r in rows] == ids["names"].tolist(),
        "Pair keys",
    )
    design = op.draw(ids["names"])
    out = {}
    for idx, level in enumerate(LEVELS):
        g = [geometry(doc, idx, r) for _, r in rows]
        projectors = op.spans(np.array([r["directions"] for r in g]))
        masks = op.groups(g)
        ix = slice(idx, None, 3)
        forces = {k: (p[k][ix, 1:], j[ix, 1:]) for k in ("j88", "j1")}
        forces.update(
            {k: (forecasts[part + "_" + m][ix, 1:4], j[ix, 1:]) for k, m in PAIRS.items()}
        )
        forces.update({k: (p[k][ix, 1:], total[ix, 1:]) for k in TOTALS})
        methods = {}
        sub = {}
        for k, (values, target) in forces.items():
            stats = op.parts(values, target, g, projectors)
            row = op.describe(stats, slice(None), design)
            methods[k] = row
            if k in PAIRS:
                expected = prior["metrics"][PAIRS[k]]["qm"][level]["mae"][1]
                require(abs(row["force"] - expected) < 1.0e-9, "Inconsistent force metric")
            if k in ("j72", "j88", "T", "TC", "p78", "p88"):
                for name, mask in masks.items():
                    if not mask.any():
                        continue
                    value = op.describe(stats, mask)
                    value["weight"] = float(stats["total"][mask].sum() / stats["total"].sum())
                    sub.setdefault(name, {})[k] = value
            if k in ("j72", "j88", "T", "TC", "p78", "p88"):
                print(
                    part,
                    level,
                    k,
                    np.round(
                        [
                            row["force"],
                            row["component"]["size"],
                            row["component"]["contact"],
                            row["component"]["top2"],
                            row["tail5"],
                        ],
                        3,
                    ).tolist(),
                )
        partitions = {}
        for k in TOTALS:
            key = "j1" if k.endswith("65") else "j" + ("72" if k.endswith("78") else "88")
            error = (p[k] - total)[ix, 1:]
            base = (p[key] - j)[ix, 1:]
            other = (p["r" + k] - (total - j))[ix, 1:]
            partitions[k] = op.cancellation(base, other, error, g)
        out[level] = dict(
            geometry=op.geometry_stats(g, projectors),
            methods=methods,
            groups=sub,
            cancellation=partitions,
        )
    return dict(results=out, label=token)


def run(a):
    require(c.digest(a.root / "evidence/spec.md") == SPEC, "Wrong protocol")
    prior = c.read(a.operators / "records/evaluation.json", PRIOR)
    require(prior["parent"] == LOCK, "Prior predictions")
    doc = panel.inputs(a.contacts)
    values = forecast.load(a.operators, LOCK)
    records = {part: phase(a, doc, part, values, prior["summary"][part]) for part in pairs.COUNTS}
    print(
        c.save(
            a.root / "records/results.json",
            dict(
                signature=dict(
                    spec=SPEC,
                    operator=c.digest(op.__file__),
                    implementation=c.digest(__file__),
                    prior=PRIOR,
                    forecasts=LOCK,
                    totals=previous.PRIOR,
                ),
                splits=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "operators", "history", "previous", "forces", "joint"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(p.parse_args())
