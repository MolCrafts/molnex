"""Generate only the calibrated 30 force labels with atomic, auditable pair checkpoints.

SCF work never sees a force-field result. The sealed plan controls subset sizes.
For blind frames the only diagnostics emitted are solver consistency checks.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import as_completed
from pathlib import Path

from rigid_force import electronic as worker
from rigid_force.references import (
    GRAD,
    POSES,
    certify,
    digest,
    ordered,
    poses,
    read,
    settings,
    validate,
    write,
)

OUTPUT = {}


def initialize(base, qm, split, limits, out):
    worker.initialize(base, qm, split, limits)
    OUTPUT["path"] = out


def verify(item, i):
    p, prior, stamp = worker.reference(i)
    if (
        item["input"] != POSES
        or item["gradient"] != GRAD
        or item["source"] != stamp
        or item["index"] != i
        or item["qm"] != worker.STATE["qm"]
        or item["pair"] != p["pair"]
        or item["split"] != p["split"]
    ):
        raise ValueError("Incompatible pair label")
    for old, new in zip(prior["values"], item["values"], strict=True):
        delta, net = validate(old, new, p["basis"], worker.STATE["limits"])
        if delta != new["energy_error"] or abs(net - new["translation"]) > 1.0e-12:
            raise ValueError("Changed certificate")


def sample(i):
    path = OUTPUT["path"] / (str(i) + ".json")
    restored = path.exists()
    if restored:
        h = digest(path)
    else:
        out = worker.compute(i)
        verify(out, i)
        h = write(path, out)
    row = read(path, h)
    verify(row, i)
    return (
        i,
        dict(
            file=h,
            cycles=max(r["cycles"] for r in row["values"]),
            translation=max(r["translation"] for r in row["values"]),
            energy=max(r["energy_error"] for r in row["values"]),
            electron=max(r["electron_error"] for r in row["values"]),
            peak=max(r["pool"] for r in row["values"]),
        ),
        restored,
    )


def verify_plan(base, root, stamp):
    plan = read(root / "evidence/label-plan.json", stamp)
    ev = root / "evidence"
    gpu, checks = certify(root, plan["gpu"])
    timing = read(ev / "speed.json", plan["speed"])
    source = settings(base, plan["qm"])
    if (
        timing["validation"] != checks
        or timing["qm"] != plan["qm"]
        or timing["pilot"] != plan["gpu"]
        or timing["code"] != digest(Path(worker.__file__))
        or gpu["provenance"] != source["status"]
        or plan["labeler"] != digest(Path(__file__))
        or plan["references"] != digest(Path(__file__).with_name("references.py"))
        or plan["protocol"] != digest(ev / "labels.md")
        or plan["workers"] not in (1, 2)
        or not 0.0 < plan["limits"]["net"] <= 0.002
        or not 0.0 < plan["limits"]["energy"] <= 0.001
        or plan["limits"].keys() != {"energy", "net"}
        or set(plan["counts"]) != {"fit", "dev", "confirm"}
        or plan["counts"]["confirm"] != 512
        or plan["counts"]["dev"] != 512
    ):
        raise ValueError("Uncalibrated label generation")
    for row in timing["trials"]:
        if min(row["frames_s"], row["peak"]) <= 0 or row["count"] != 24 or row["repeat"] > 1.0e-4:
            raise ValueError("Incomplete timing")
    if [v["workers"] for v in timing["trials"]] != [1, 2]:
        raise ValueError("Different capacity sweep")
    return plan


def batch(pool, ids, name):
    start = time.monotonic()
    records = {}
    jobs = {pool.submit(sample, i): i for i in ids}
    restored = 0
    worst = dict(translation=0.0, energy=0.0, electron=0.0, cycles=0, peak=0)
    try:
        for job in as_completed(jobs):
            i, stats, old = job.result()
            if jobs[job] != i or i in records:
                raise ValueError("Index mismatch")
            records[i] = stats
            restored += int(old)
            for k in worst:
                worst[k] = max(worst[k], stats[k])
            n = len(records)
            if n % 32 == 0 or n == len(ids):
                print(
                    name,
                    n,
                    len(ids),
                    round(time.monotonic() - start, 2),
                    restored,
                    worst,
                    flush=True,
                )
    except BaseException:
        for f in jobs:
            f.cancel()
        raise
    return records


def run(base, root, plan_hash, parts):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    plan = verify_plan(base, root, plan_hash)
    rows = poses(base)["records"]
    if not parts or len(set(parts)) != len(parts):
        raise ValueError("Invalid split list")
    for name in parts:
        ids = ordered(rows, name, plan["counts"][name])
        if ids != plan["indices"][name]:
            raise ValueError("Changed sample")
        dest = root / "qm" / name
        dest.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(
            plan["workers"],
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(base, plan["qm"], name, plan["limits"], dest),
        ) as pool:
            test = batch(pool, ids[:4], "checkpoint")
            replay = batch(pool, ids[:4], "reload")
            if test != replay:
                raise ValueError("Incompatible restart")
            results = batch(pool, ids, name)
            if set(results) != set(ids) or not all(test[k] == results[k] for k in test):
                raise ValueError("Incomplete panel")
        out = dict(
            plan=plan_hash,
            split=name,
            input=POSES,
            indices=ids,
            records=results,
            source=digest(Path(__file__)),
        )
        print(name, write(root / "qm" / (name + ".json"), out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("plan_hash")
    p.add_argument("parts", nargs="+", choices=("fit", "dev", "confirm"))
    run(**vars(p.parse_args()))
