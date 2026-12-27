"""CPU replay of the 27A staging, including both full-capacity four-pair overfits.

Run with only the signed staging directory on PYTHONPATH. This does not
issue an approval or replace the separate preflight on the target A100.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from nonbonded.fit import inspect, manifest, signature
from nonbonded.identity import digest, save
from nonbonded.kernel import CAPS, TOL, predict, schedule, start, step
from nonbonded.launch import review
from nonbonded.oracle import accuracy_cases, error, explain, organic_ids, parity, test_ids
from nonbonded.packing import Samples


def tiny(data, capacity, organic):
    ids = (organic_ids if organic else test_ids)(data)
    if (
        len(ids) != 4
        or not np.isin(ids, data.fit).all()
        or not np.all(data.arr["domain"][ids] == organic)
    ):
        raise ValueError("Incorrect tiny set")
    batch = data.pack(ids, capacity)
    state = start("cpu")
    history = []
    for rate in schedule(512, "cpu"):
        state, log = step(state, data.fixed, batch, rate)
        history.append(log)
    summary = inspect(state, history, data)
    values = torch.stack(history).numpy()[:, 1:3]
    ratio = np.divide(
        values[-16:].mean(0), values[0], out=np.zeros_like(values[0]), where=values[0] > 0
    )
    print("tiny", organic, ids, ratio, flush=True)
    if (
        not (values[0, 0] > 0).all()
        or (organic and values[:, 1].any())
        or (not organic and not (values[0, 1] > 0).all())
        or not (ratio[0] < 0.12).all()
        or not (ratio[1] < 0.30).all()
    ):
        raise ValueError("Tiny failure")
    return dict(summary, geometry=ids.tolist(), initial=values[0].tolist(), ratio=ratio.tolist())


def check(root):
    protocol = manifest(root)
    here = Path(__file__).resolve()
    if Path(step.__code__.co_filename).resolve() != (root / "src/nonbonded/kernel.py").resolve():
        raise ValueError("Mixed environments")
    try:
        review(root)
    except FileNotFoundError:
        pass
    else:
        raise ValueError("Already approved")
    data = Samples(root, "cpu")
    layouts = []
    for cap in CAPS:
        plan, c = data.plan(cap)
        layouts.append(data.describe(plan, c))
        for key in ("fit", "dev"):
            batches = data.batchset(plan, c, key)
            print(cap, key, len(batches), layouts[-1][key]["fill"], flush=True)
            del batches
    plan, c = data.plan(CAPS[0])
    graph = explain(data, data.pack(plan["fit"][0], c))
    details = parity(
        data, accuracy_cases(data), c, torch.compile(step, backend="eager", fullgraph=True)
    )
    ids = plan["fit"][0]
    batch = data.pack(ids, c)
    params = start("cpu")[0]
    raw = torch.compile(predict, backend="eager", fullgraph=True)(params, data.fixed, batch)
    details["prediction"] = error(raw, predict(params, data.fixed, batch))
    reference = np.column_stack((data.arr["rep0"][ids], data.arr["disp0"][ids]))
    details["numpy"] = error(raw[: len(ids), 0, :2], torch.from_numpy(reference))
    details["finite"] = bool(torch.isfinite(raw).all())
    print("parity", graph, details, flush=True)
    if (
        any(
            not 0 <= details[k] < TOL
            for k in (
                "loss",
                "forward",
                "grad",
                "dead",
                "update",
                "compiled_update",
                "compiled_loss",
                "compiled_grad",
                "directional",
                "prediction",
                "numpy",
            )
        )
        or min(details["per_head"]) <= 0
        or not details["finite"]
        or any(t["breaks"] or t["graphs"] != 1 for t in graph.values())
    ):
        raise ValueError("CPU parity")
    trials = [tiny(data, c, k) for k in (False, True)]
    info = dict(
        task=protocol,
        signature=signature(protocol),
        code=digest(here),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        trials=trials,
        explain=graph,
        parity=details,
        layouts=layouts,
    )
    print(save(root / "evidence/cpu-check.json", info))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(p.parse_args().root)
