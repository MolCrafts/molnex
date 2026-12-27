"""Bounded double-precision checks before the finite linear calibration."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from charge_projection import bridge, population, transfer
from charge_projection import operators as op
from compact_response import fit
from field_response.common import require
from nonbonded.identity import digest, save

OPS = "ffd36ad22e5418d9468aaa6050a1126eafd8930d49d6a4f46a9dd6602674e559"
TF = "488bff161797e76bca5854302d0aa19f9d797f0513946dff4c766cf3f401c0d1"


@torch.inference_mode()
def run(a):
    require(
        digest(a.root / "evidence/spec.md") == population.SPEC
        and digest(op.__file__) == OPS
        and digest(transfer.__file__) == TF,
        "Different experiment",
    )
    require(torch.get_num_threads() == 1, "One CPU thread")
    cached = fit.rows(a.dev)
    data = [
        item
        for net in (-1, 0, 1)
        for item in [t for t in cached if t[0]["split"] == "fit" and t[0]["net"] == net][:12]
    ]
    rows = [t[0] for t in data]
    require(len(data) == 36 and len({r["group"] for r in rows}) == len(data), "Pilot coverage")
    models = bridge.load(a)
    started = perf_counter()
    ref = dict(bridge.sections(models, rows[:6] + rows[12:13] + rows[24:25], 1))
    blank = perf_counter() - started
    started = perf_counter()
    batched = dict(bridge.sections(models, rows))
    seconds = perf_counter() - started
    errors = []
    for j, i in enumerate([*range(6), 12, 24]):
        for k in transfer.BASES:
            errors.append(float(abs(batched[i][k].state - ref[j][k].state).max()))
    require(max(errors) < 1e-9, "Graph packing")
    reports = {}
    for k in transfer.BASES:
        w = models[2][k]
        tests = []
        stats = []
        t0 = perf_counter()
        for i, (_, x, y) in enumerate(data):
            g = batched[i][k]
            r = op.make(g, w, x, y)
            if i % 3 == 0:
                stats.append(op.verify(r, g, w, x, 135 + i))
            tests.append(r)
        t1 = perf_counter()
        gram = sum(map(op.measure, tests))
        t2 = perf_counter()
        proof = op.pilot(tests)
        require(np.isfinite(gram).all(), "Compressed matrix")
        reports[k] = dict(
            fit=proof,
            checks={field: max(v[field] for v in stats) for field in stats[0]},
            obs_s=t1 - t0,
            gram_s=t2 - t1,
        )
        print(k, reports[k], flush=True)
    print(
        save(
            a.root / "records/pilot.json",
            dict(
                program=digest(__file__),
                spec=population.SPEC,
                operators=OPS,
                transfer=TF,
                features=digest(bridge.__file__),
                single_s=blank,
                batch_s=seconds,
                graphs=len(rows),
                atoms=sum(len(r["z"]) for r in rows),
                frames=sum(r["frames"] for r in rows),
                peak_pack=max(errors),
                results=reports,
                torch=str(torch.__version__),
                numpy=np.__version__,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "dev", "student", "compact"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
