"""Compare the selected tiny subnets to R1, frozen priors and the largest observed drift cases."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from compact_prior import model, project
from compression import activations as act
from compression import measure, tails
from field_response.common import require
from nonbonded.identity import digest, read, save
from predict import graph

FIT = "fc76eb6fd399d7b36b99b966ef661ded1bfc252b3e9c225400ef7502eb2e2448"
TAILS = "ea4f580b13fe8e9341ef3033702abd0fed53ac2e7301aa42f4a3995a5c578ecb"


def chosen(root):
    h = read(root / "records/fit.json", FIT)
    path = root / "records/fit.npz"
    require(
        h["spec"] == digest(root / "evidence/spec.md") == project.SPEC
        and h["source"] == digest(project.__file__)
        and h["model_code"] == digest(model.__file__)
        and h["arrays"] == digest(path),
        "Changed calibration",
    )
    with np.load(path, allow_pickle=False) as f:
        return {k: f[v] for k, v in h["chosen"].items()}


def controls(base, items, frames, pred):
    receipts = read(base / "analysis/records.json", measure.panel.PROOFS["records"])
    matches = {r["key"]: r["scores"] for r in receipts}
    values = []
    for item in items:
        for j in item["poses"]:
            rec = matches[frames[j]["subset"] + "/" + item["uid"] + "_base"]
            values.append([rec[k][1] for k in ("b7s", "b5all_direct", "b5all_full")])
    gap = abs(np.array(values) - np.linalg.norm(pred, axis=-1))
    require(gap.max() < 1.0e-8, "Prior not reproduced")
    return float(gap.max())


@torch.inference_mode()
def run(root, source, base):
    selected = chosen(root)
    known = read(source / "records/tails.json", TAILS)
    subset = known["results"]["both32"]["independent"]["cases"]
    items, frames = measure.study(source)
    graphs = [graph(r["z"], r["graph"]) for r in items]
    g = measure.geometry(items, frames, graphs)
    z = np.concatenate([r["z"] for r in items])
    src = source / "records/tables-full.npy"
    originals = read(source / "records/measured.json", tails.MEASUREMENT)
    require(digest(src) == originals["results"]["full"]["tables"], "R1 predictions changed")
    baseline = np.load(src, allow_pickle=False)[: len(z)]
    ref = measure.scores(baseline, items, g)
    teacher = act.model(base)
    cases = {}
    paths = {}
    for kind, w in dict(prior=None, **selected).items():
        net = model.Compact(teacher, kind, w)
        count = sum(v.numel() for v in net.parameters())
        require(
            count < 2500000 and all("backbone" not in name for name, _ in net.named_parameters()),
            "Not compact",
        )
        start = time.perf_counter()
        table = measure.forward(net, graphs, 1024)
        seconds = time.perf_counter() - start
        gap = measure.check(table, graphs)
        cur = measure.scores(table, items, g)
        if kind == "prior":
            worst = controls(base, items, frames, cur[0])
        else:
            subset_graphs = graphs[:16]
            check = measure.forward(net, subset_graphs, 1)
            np.testing.assert_allclose(check, table[: len(check)], rtol=0, atol=1.0e-9)
        summary = measure.aggregate(items, g, cur, ref)
        path = root / f"records/tables-{kind}.npy"
        np.save(path, table, allow_pickle=False)
        shifts = []
        for r in subset:
            j = items[r["ledger_row"]]["poses"][0]
            shifts.append(float(np.linalg.norm(cur[0][j, 2]) - np.linalg.norm(ref[0][j, 2])))
        paths[kind] = (path, digest(path))
        cases[kind] = dict(
            params=count,
            seconds=seconds,
            charge_check=gap,
            metrics=summary,
            test=measure.charges(table, baseline, z),
            tables=digest(path),
            increase_on_11_D=shifts,
        )
        print(
            kind,
            count,
            round(seconds, 2),
            [
                round(summary[k]["r1_full"]["error_D"]["mean"], 4)
                for k in ("first", "second", "response", "response_-1")
            ],
            round(max(shifts), 3),
            flush=True,
        )
    print(
        save(
            root / "records/review.json",
            dict(
                code=digest(__file__),
                source=FIT,
                parent=tails.MEASUREMENT,
                subset=TAILS,
                prior_gap=worst,
                results=cases,
                tails=tails.inspect(source, paths),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "run"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.root, a.source, a.run)
