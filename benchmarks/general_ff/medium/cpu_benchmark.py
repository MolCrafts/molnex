"""Measure graph-only offline computation. Loading and writing are deliberately separate."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch

from medium.batch import ATOM_LIMIT, infer
from medium.shards import load
from medium.validate_reference import PANELS, checked, digest, read
from predict import graph
from reference import ELEMENTS
from train import save_json

HCNO = (1, 6, 7, 8)


def population(path):
    book = read(checked(path / "probes/panel.json", PANELS["legacy"]))
    rows = [r for r in book["records"] if set(r["z"]) <= set(HCNO)]
    if len(rows) != 156:
        raise ValueError("Unexpected CHNO sample")
    return [graph(r["z"], r["graph"]) for r in rows]


def check(actual, expected):
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            raise ValueError("Missing head")
        return max(check(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return max(check(a, b) for a, b in zip(actual, expected, strict=True))
    if actual.shape != expected.shape:
        raise ValueError("Invalid shape")
    if actual.numel() == 0:
        return 0.0
    gap = float((actual - expected).abs().max())
    if not 0 <= gap <= 1e-10:
        raise ValueError(("batch disagreement", gap))
    return gap


def invoke(model, graphs, limit):
    if limit == 0:
        return len(graphs), [model(g, reference=True) for g in graphs]
    values = []
    calls = 0
    for batch, result in infer(model, graphs, limit):
        values.extend(result)
        calls += 1
    return calls, values


@torch.inference_mode()
def measure(model, graphs, limits, repeats):
    if repeats < 1 or len(set(limits)) != len(limits):
        raise ValueError("Wrong test protocol")
    _, target = invoke(model, graphs, 0)
    samples = {k: [] for k in limits}
    counts = {}
    worst = 0.0
    rng = np.random.default_rng(137)
    for _ in range(repeats):
        for budget in rng.permutation(limits).tolist():
            start = time.perf_counter()
            n, tables = invoke(model, graphs, budget)
            seconds = time.perf_counter() - start
            samples[budget].append(seconds)
            counts[budget] = n
            worst = max(worst, check(tables, target))
            del tables
            print(model.profile, budget, n, round(seconds, 4), flush=True)
    timings = {
        str(k): dict(
            seconds=v,
            median=float(np.median(v)),
            calls=counts[k],
            molecules_per_s=len(graphs) / float(np.median(v)),
            speedup=float(np.median(samples[0]) / np.median(v)),
        )
        for k, v in samples.items()
    }
    return dict(max_error=worst, comparisons=repeats * len(limits) * len(graphs), timings=timings)


def run(weights, stamp, route, profiles, limits, repeats):
    rows = population(route)
    out = dict(
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        graphs=len(rows),
        atoms=sum(len(r["z"]) for r in rows),
        panel=PANELS["legacy"],
        manifest=stamp,
        settings={},
    )
    for name in profiles:
        elements = ELEMENTS if name == "joint" else HCNO
        start = time.perf_counter()
        model, meta = load(weights, elements, name, expected_hash=stamp)
        load_seconds = time.perf_counter() - start
        result = measure(model, rows, limits, repeats)
        out["settings"][name] = dict(
            load_seconds=load_seconds, parameters=meta["retained"], bytes=meta["bytes"], **result
        )
        del model
        gc.collect()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("route", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    frozen = read(args.root / "analysis/frozen.json")
    path = args.root / "shards/b8m"
    if digest(path / "manifest.json") != frozen["manifest"]:
        raise ValueError("Mismatched slice")
    torch.set_num_threads(1)
    result = run(
        path,
        frozen["manifest"],
        args.route,
        ("joint", "effective", "point", "cloud"),
        (0, ATOM_LIMIT),
        args.repeats,
    )
    save_json(result, args.root / "analysis/cpu.json")
