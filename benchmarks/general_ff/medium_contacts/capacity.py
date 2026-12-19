"""One A100, with 1 and 2 RKS processes. Only the six registered fit pairs are used."""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from medium_contacts import quantum as qm
from rigid_force.references import digest, write

CAP = 31 * 2**30
WORK = {}


def setup(root, cap):
    import cupy as cp

    data = qm.manifest(root)
    status = qm.dft.versions(True)
    if status["memory"] < 77 * 2**30 or not 0 < cap <= CAP:
        raise RuntimeError("Unexpected hardware or memory budget")
    cp.get_default_memory_pool().set_limit(size=cap)
    WORK.clear()
    WORK.update(info=status, doc=data, pairs={r["key"]: r for r in data["records"]})


def compute(index, small=False):
    data = WORK["doc"]
    k, j = data["probes"][index]
    record = WORK["pairs"][k]
    p = record["poses"][j]
    identifiers = (p["a"], p["b"])
    if any((t["a"], t["b"]) != identifiers for t in record["poses"]):
        raise ValueError("Mismatched orientation")
    table = {t: qm.monomer(data, t, True) for t in identifiers}
    rows = []
    for n in [j] if small else [j, (j + 1) % 3]:
        rows.append(qm.frame(data, record, n, table.__getitem__, True))
    result = dict(
        index=index,
        gpu=WORK["info"],
        pid=os.getpid(),
        isolated={k: v[0] for k, v in table.items()},
        frames=rows,
    )
    print(
        "trial",
        index,
        small,
        [round(v["wall"], 3) for v in rows],
        max(r["pool"] for r in rows),
        flush=True,
    )
    gc.collect()
    return result


def trial(root, workers):
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=setup,
        initargs=(root, CAP),
        mp_context=mp.get_context("spawn"),
    ) as pool:
        warm = list(pool.map(compute, (0, 3), (True, True)))
        start = time.monotonic()
        rows = list(pool.map(compute, range(6)))
        elapsed = time.monotonic() - start
    if len({r["pid"] for r in rows}) != workers:
        raise ValueError("Worker coverage")
    frames = [v for r in rows for v in r["frames"]]
    stats = dict(
        workers=workers,
        seconds=elapsed,
        count=len(frames),
        dimer=sum(v["wall"] for v in frames),
        isolated=sum(v["seconds"] for r in rows for v in r["isolated"].values()),
        peak=max(v["pool"] for r in warm + rows for v in r["frames"]),
    )
    if stats["count"] != 12 or not 0 < stats["peak"] <= CAP:
        raise ValueError("Invalid trial")
    print("completed", stats, flush=True)
    return dict(stats=stats, warm=warm, records=rows)


def sweep(root, gpu, output):
    if output.exists():
        raise FileExistsError(output)
    target = qm.read(root / "evidence/gpu.json", gpu)
    if (
        not target["gpu"]
        or target["program"] != digest(Path(qm.__file__))
        or target["design"] != qm.DESIGN
        or set(target["records"]) != {str(i) for i in range(6)}
    ):
        raise ValueError("Incomplete pilot")
    trials = []
    for n in (1, 2):
        t = trial(root, n)
        diffs = []
        for r in t["records"] + t["warm"]:
            base = target["records"][str(r["index"])]["dimer"]
            observed = r["frames"][0]
            if r["gpu"] != target["status"] or any(
                base[k] != observed[k] for k in ("pair", "key", "orientation", "pose", "nao")
            ):
                raise ValueError("Changed pilot")
            diffs.append(
                [
                    abs(base["interaction"] - observed["interaction"]),
                    float(np.linalg.norm(np.subtract(base["force"], observed["force"]))),
                ]
            )
        peak = np.max(diffs, axis=0)
        if not np.isfinite(peak).all() or peak.max() > 0.0001:
            raise ValueError(("Inconsistent GPU trials", peak))
        t["repeat"] = peak.tolist()
        trials.append(t)
        if n == 1 and t["stats"]["peak"] > 30 * 2**30:
            break
    out = dict(
        program=digest(Path(__file__)),
        quantum=digest(Path(qm.__file__)),
        budget=CAP,
        calibration=gpu,
        design=qm.DESIGN,
        trials=trials,
    )
    print(write(output, out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("gpu")
    p.add_argument("output", type=Path)
    sweep(**vars(p.parse_args()))
