"""Evaluate the new, distinct poses with the same locked electronic-structure kernel."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import challenge_qm
import numpy as np
from challenge_qm import BASIS, digest, evaluate

import qm_provenance

PANEL = "deaf74db707f4ac5d9156a581bb7cda51a21885c860737ea7675d82eb8841a96"
SELECTED = "4aa1f72fced45812ec8260488abc87d86adc2ad34f458361d85b9147682dc1a9"
SOURCE = "f240742e53288bd99a2b446a8b28dea0929e05fd5ee5e2cfdcc0e26079844aea"
CALCULATOR = qm_provenance.MOLPY


def solve(task):
    placement, path, row, threads, scales = task
    if placement is not None:
        os.sched_setaffinity(0, placement)
    # Source MBIS moments are only used by the discarded dipole diagnostic.
    result = evaluate((path, row, threads, PANEL, scales))
    file = path / (row["uid"] + "_base.npz")
    with np.load(file) as data:
        qm_provenance.calculator(data, CALCULATOR)
        if (
            str(data["panel_hash"]) != PANEL
            or str(data["version"]) != "2.15.1"
            or abs(float(data["electrons"]) - (sum(row["z"]) - row["net"])) >= 1e-6
        ):
            raise ValueError("Wrong quantum result")
        return (
            row["uid"],
            digest(file),
            float(data["seconds"]),
            bool(data["newton"]),
            bool(result.get("cached", False)),
        )


def run(a):
    folder = a.root / "probes"
    original = a.geometry / "probes/panel.json"
    if (
        digest(folder / "panel.json") != PANEL
        or digest(folder / "selection.json") != SELECTED
        or digest(original) != SOURCE
        or qm_provenance.writer(challenge_qm) != CALCULATOR
    ):
        raise ValueError("Wrong calculator or panel")
    panel = json.loads((folder / "panel.json").read_bytes())
    rows = panel["records"]
    if (
        panel["basis"] != BASIS
        or panel["selection"] != SELECTED
        or len(rows) != 126
        or panel["grid_level"] != 4
        or digest(folder / "points.npz") != panel["points_sha256"]
    ):
        raise ValueError("Wrong method or input geometry")
    source = {v["uid"]: v for v in json.loads(original.read_bytes())["records"]}
    for r in rows:
        old = source[r["uid"]]
        if any(r[k] != old[k] for k in ("net", "z", "group", "band")):
            raise ValueError("Changed molecular identity")
        r["reference"] = {k: old["reference"][k] for k in ("q", "mu")}
    cpus = sorted(os.sched_getaffinity(0))
    if not (1 <= a.workers <= 16 and a.threads == 4 and len(cpus) >= a.workers * a.threads):
        raise ValueError("Check CPU allotment")
    # A private executor per CPU group pins all BLAS and integral worker threads.
    order = sorted(rows, key=lambda v: -sum(3 if z == 1 else 8 if z < 11 else 12 for z in v["z"]))
    start = time.monotonic()
    print("start", time.time(), a.workers, a.threads, flush=True)
    from queue import SimpleQueue

    free = SimpleQueue()
    pools = []
    for i in range(a.workers):
        pools.append(ProcessPoolExecutor(1))
        free.put(i)
    active = {}
    errors = []
    finished = {}

    def launch(row):
        i = free.get()
        selected = cpus[i * a.threads : (i + 1) * a.threads]
        fut = pools[i].submit(solve, (selected, folder, row, a.threads, panel["scales"]))
        active[fut] = (i, row["uid"])

    try:
        todo = iter(order)
        for _ in pools:
            launch(next(todo))
        while active:
            future = next(as_completed(tuple(active)))
            i, k = active.pop(future)
            free.put(i)
            try:
                uid, stamp, seconds, newton, cached = future.result()
                if uid != k:
                    raise ValueError("Wrong case")
                finished[k] = stamp
                print(
                    len(finished),
                    round(time.monotonic() - start, 1),
                    uid,
                    round(seconds, 2),
                    newton,
                    cached,
                    flush=True,
                )
            except Exception as exc:
                errors.append(k)
                print("FAIL", k, repr(exc), flush=True)
            item = next(todo, None)
            if item is not None:
                launch(item)
    finally:
        for executor in pools:
            executor.shutdown()
    if errors or len(finished) != 126:
        raise ValueError(errors)
    summary = dict(
        panel=PANEL,
        selection=SELECTED,
        calculator=CALCULATOR,
        code=digest(Path(__file__)),
        workers=a.workers,
        threads=a.threads,
        seconds=time.monotonic() - start,
        files=finished,
    )
    (folder / "complete.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("complete", len(finished), round(summary["seconds"], 1), time.time())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("geometry", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
