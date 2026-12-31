"""Measure convergence on the original and enlarged fit-only batches with no reweighting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fixed_fit.contract import digest, require, save
from fixed_fit.solver import functions, initial, schedule
from medium_fit import training


def curve(data, ids, case, capacity, steps):
    require(np.isin(ids, data.fit).all(), "Non-training samples")
    f, b = data.tiny_batch(case, ids, capacity)
    k = data.model
    step, predict = functions(k)
    state = initial(k, "cpu")
    trace = []
    out = {}
    for j, lr in enumerate(schedule(k, steps, "cpu"), start=1):
        before = state
        state, item = step(state, f, b, lr)
        trace.append(item)
        if j == 1 or j % 256 == 0:
            pred = predict(before[0], f, b).numpy()
            first = trace[0][1:-2].numpy()
            last = torch.stack(trace[-16:]).mean(0)[1:-2].numpy()
            ratio = np.divide(last, first, out=np.zeros_like(first), where=first > 0)
            print(case, len(ids), j, ratio.max(axis=1).round(5), flush=True)
            out[str(j)] = dict(
                energy=pred[:, :, 0].tolist(),
                dispersion=pred[:, :, 1].tolist(),
                force=np.linalg.norm(pred[:, :, 2:], axis=-1).tolist(),
                ratio=ratio.tolist(),
            )
    return dict(ids=ids.tolist(), trace=out)


def run(root, stamp, steps, out):
    torch.set_num_threads(1)
    require(
        digest(root / "cache/fitting.json") == stamp and steps > 0 and steps % 512 == 0,
        "Invalid run",
    )
    d = training.Samples(root, "cpu")
    _, capacity = d.plan(d.model.CAPS[0])
    points = {}
    for key in ("des", "gradient", "medium"):
        ids = d.tiny_ids(key)
        if key == "medium":
            old = np.r_[ids[0], ids[4:7]]
        else:
            old = ids[:4]
        for g, sub in (("original", old), ("enlarged", ids)):
            if g == "enlarged" and len(sub) == len(old):
                continue
            n = steps if key == "des" else 512
            points[key + "-" + g] = curve(d, sub, key, capacity, n)
    print(save(out, dict(stamp=stamp, code=digest(Path(__file__)), points=points)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("steps", type=int)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
