"""Inspect all near-collinear frame failures without looking at holdout errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cluster_transfer import data
from native_rank import frames, selection
from nonbonded.identity import save


def run(a):
    torch.set_num_threads(1)
    rows, _ = data.inputs(a.base)
    probes = {}
    for row in rows:
        for k, x in zip(row["molecules"], np.split(row["x"], [row["n"]], axis=1), strict=True):
            if k not in probes:
                probes[k] = x[0]
    cfg = data.setting("p30r2")
    cfg.update(short_range="off", penetration=False)
    plan = selection.plan(a.weights, cfg, sorted({z for r in rows for z in r["elements"]}))
    model = selection.load(a.weights, plan)
    items = {s: (s, x[None]) for s, x in probes.items()}
    tables, count = selection.evaluate(items, model, plan)
    failures = []
    for s, x in probes.items():
        r = tables[s]
        adj = frames.neighbors(r)
        mu, quad = frames.original(r, torch.tensor(x))
        for i, (m, t) in enumerate(zip(mu.numpy(), quad.numpy(), strict=True)):
            try:
                frames.choose(x, adj, i, m, t)
            except ValueError as exc:
                j = min(adj[i])
                z = x[j] - x[i]
                z = z / np.linalg.norm(z)
                mz = z @ m
                zz = z @ t @ z
                approx = zz * (1.5 * np.outer(z, z) - 0.5 * np.eye(3))
                closure = float(
                    np.linalg.norm(sum((x[k] - x[i]) / np.linalg.norm(x[k] - x[i]) for k in adj[i]))
                )
                case = dict(
                    smiles=s,
                    id=i,
                    index=r["recipe"][i],
                    z=j,
                    closure=closure,
                    mu=float(np.linalg.norm(m - mz * z)),
                    q=float(np.linalg.norm(t - approx)),
                    error=str(exc),
                )
                failures.append(case)
                print(case, flush=True)
    print(save(a.dest, dict(graphs=count, failed=failures)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["base", "weights", "dest"]:
        p.add_argument(k, type=Path)
    run(p.parse_args())
