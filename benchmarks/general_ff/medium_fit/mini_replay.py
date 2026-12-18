"""Independent CPU replay of the live contacts in a miniature diagnostic batch.

Only the real site rows addressed by the chosen pairs are projected. The comparator
replays first and last updates with the unchanged padded production tensors.
No results from this diagnostic are used as optimizer or calibration state.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fixed_fit.contract import digest, require, save, tiny_steps
from fixed_fit.solver import functions, initial, schedule
from medium_fit import training


def replay(runner, case, cap):
    kernel = runner.model
    ids = runner.tiny_ids(case)
    require(np.isin(ids, runner.fit).all(), "Non-fitting data")
    state = initial(kernel, "cpu")
    fixed, batch = runner.fixed, runner.pack(ids, cap)
    f, b = runner.tiny_batch(case, ids, cap)
    step, _ = functions(kernel)
    records = []
    errors = []
    total = 0.0
    for j, lr in enumerate(schedule(kernel, tiny_steps(kernel), "cpu")):
        t = time.monotonic()
        after, item = step(state, f, b, lr)
        total += time.monotonic() - t
        if j in (0, tiny_steps(kernel) - 1):
            other, ref = step(state, fixed, batch, lr)
            pairs = list(zip((*other, ref), (*after, item), strict=True))
            for left, right in pairs:
                torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)
            errors.append([float((u - v).abs().max()) for u, v in pairs])
        records.append(item)
        state = after
    values = torch.stack(records).numpy()[:, 1:-2]
    start = values[0]
    last = values[-16:].mean(0)
    limit = np.asarray(kernel.LIMITS[case])
    active = limit > 0
    require((start[active] > 0).all() and (values[:, ~active] == 0).all(), "Invalid mask")
    ratio = np.divide(last, start, out=np.zeros_like(start), where=active)
    passed = bool((ratio[active] < limit[active]).all())
    print(
        case,
        ids.tolist(),
        len(f[0]),
        len(b[1]),
        round(total, 2),
        np.amax(errors),
        passed,
        ratio.max(axis=1).round(5),
        flush=True,
    )
    return dict(
        ids=ids.tolist(),
        sites=len(f[0]),
        contacts=len(b[1]),
        seconds=total,
        checks=errors,
        passed=passed,
        ratio=ratio.tolist(),
        initial=start.tolist(),
        last16=last.tolist(),
    )


def run(root, stamp, out):
    torch.set_num_threads(1)
    require(digest(root / "cache/fitting.json") == stamp, "Changed training cache")
    data = training.Samples(root, "cpu")
    _, cap = data.plan(data.model.CAPS[0])
    stats = {k: replay(data, k, cap) for k in data.model.LIMITS}
    print(
        save(
            out,
            dict(
                inputs=stamp,
                version=digest(Path(__file__)),
                tiny=tiny_steps(data.model),
                summary=stats,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
