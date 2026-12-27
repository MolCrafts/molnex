"""Bounded cost, initial-density, grid, and translation checks on four fit pairs."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from halogen_contacts import quantum as q

TASKS = ("dense", "blocks", "default", "translate")
EXPECTED = {"Br1-p1", "I1-p1", "Br7-p4", "I7-p4"}


def calc(item):
    row, tag, out = item
    q.validate_workers()
    start = time.monotonic()
    level = "dense" if tag == "dense" else "standard"
    k = 4 if tag == "translate" else 0
    p = row["poses"][k]
    if p["angle"] != 180 or p["distance"] != (5.0 if k else 2.5) or row["role"] != "fit":
        raise ValueError("Incorrect calibration")
    n = row["n"]
    z = row["z"]
    x = p["x"]
    mono = (q.solve(z[:n], x[:n], level), q.solve(z[n:], x[n:], level))
    final = q.dimer(row, k, mono, level, tag == "default")
    elapsed = time.monotonic() - start
    meta = dict(**final, task=tag, source=q.DESIGN, seconds=elapsed, parts=[v for v, _ in mono])
    file = out / (row["key"] + "-" + tag + ".json")
    stamp = q.write(file, meta)
    print(
        row["key"],
        tag,
        round(elapsed, 2),
        meta["combined"]["cycles"],
        meta["combined"]["rss_kib"],
        stamp,
        flush=True,
    )
    return file.name, stamp, meta


def review(values):
    results = {}
    for key in sorted(EXPECTED):
        v = {r["task"]: r for r in values if r["key"] == key}
        if set(v) != set(TASKS):
            raise ValueError("Incomplete calibration")
        x = v["blocks"]
        y = v["translate"]
        d = abs(x["interaction"] - v["default"]["interaction"])
        t = max(abs(a - b) for a, b in zip(x["monomers"], y["monomers"], strict=True)) * q.KCAL
        g = v["dense"]["interaction"] - x["interaction"]
        results[key] = dict(
            default_delta=d, translation=t, dense_delta=g, passed=max(d, t) <= 0.001
        )
        print(key, results[key], flush=True)
    return results


def run(root, tag, workers):
    source = q.load(root)
    rows = [r for r in source["records"] if r["pilot"]]
    if (
        {r["key"] for r in rows} != EXPECTED
        or len(rows) != 4
        or any(r["role"] != "fit" for r in rows)
    ):
        raise ValueError("Pilot pairs")
    q.validate_workers()
    if not 1 <= workers <= 16 or len(os.sched_getaffinity(0)) < workers * q.THREADS:
        raise ValueError("CPU limit")
    disk = shutil.disk_usage(os.environ["PYSCF_TMPDIR"]).free / 2**30
    if disk < 2 * workers:
        raise ValueError(("Temporary storage in GiB", disk))
    print("cpu", len(os.sched_getaffinity(0)), "workers", workers, "tmp_free_GiB", disk, flush=True)
    directory = root / "pilot" / tag
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    items = [(row, t, directory) for row in rows for t in TASKS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        data = list(pool.map(calc, items))
    values = [v for _, _, v in data]
    checks = review(values)
    result = dict(
        source=q.DESIGN,
        code=q.digest(Path(__file__)),
        engine=q.digest(Path(q.__file__)),
        workers=workers,
        seconds=time.monotonic() - start,
        files={k: s for k, s, _ in data},
        checks=checks,
        passed=all(r["passed"] for r in checks.values()),
        max_rss_kib=max(r["combined"]["rss_kib"] for r in values),
    )
    print(q.write(directory / "index.json", result))
    if not result["passed"]:
        raise ValueError("Different initialization or translation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("--workers", type=int, default=16)
    run(**vars(p.parse_args()))
