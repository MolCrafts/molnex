"""Geometry and initial-guess checks on four fitting pairs, isolated from the holdouts."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from halogen_contacts import quantum as q

PLAN = "62d4b99a6602e5e3af023e45b80445e9e062f67314b21cfb73ef90b48e93f19a"
DESIGN = "4db686228ab368384adca0f329c0de1c88a6b6f9faf20c78f44e91a6480502c6"
ENGINE = "a1073c6bcbc6207df08e7add7587720f8f17c222af7321758477da3f7024c4b1"


def check(root, workers):
    q.validate_workers()
    path = root / "records/design.json"
    if (
        q.digest(path) != DESIGN
        or q.digest(root / "evidence/spec.md") != PLAN
        or q.digest(Path(q.__file__)) != ENGINE
        or not 1 <= workers <= 20
        or len(os.sched_getaffinity(0)) < workers * q.THREADS
        or shutil.disk_usage(os.environ["PYSCF_TMPDIR"]).free < 3 * workers * 2**30
    ):
        raise ValueError("Incompatible machine or source")
    return json.loads(path.read_bytes())


def solve(item):
    folder, row, k, level = item
    q.validate_workers()
    if row["role"] != "fit" or not row["pilot"]:
        raise ValueError("Not a fitting pair")
    t = time.monotonic()
    n = row["n"]
    pose = row["poses"][k]
    parts = [q.solve(row["z"][sl], pose["x"][sl], level) for sl in (slice(None, n), slice(n, None))]
    blocks = q.dimer(row, k, parts, level)
    alternate = q.dimer(row, k, parts, level, default=True) if level == "standard" else None
    err = abs(blocks["interaction"] - alternate["interaction"]) if alternate is not None else None
    name = f"{row['key']}-{k}-{level}.json"
    results = [b for b in (blocks, alternate) if b is not None]
    all_scf = [p[0] for p in parts] + [v["combined"] for v in results]
    if not all(p["converged"] and p["error"] < 1e-7 and p["gap"] > 0 for p in all_scf):
        raise ValueError("Invalid orbital or electron check")
    h = q.write(
        folder / name,
        dict(
            source=DESIGN,
            engine=ENGINE,
            singles=[p[0] for p in parts],
            primary=blocks,
            other=alternate,
            error=err,
            seconds=time.monotonic() - t,
        ),
    )
    return (
        name,
        h,
        row["key"],
        k,
        level,
        blocks["interaction"],
        err,
        max(p["rss_kib"] for p in all_scf),
        max(p["cycles"] for p in all_scf),
    )


def probe(root, tag):
    start = time.monotonic()
    book = check(root, 16)
    folder = root / "pilot" / tag
    folder.mkdir(parents=True)
    jobs = [
        (folder, r, k, level)
        for r in book["pilot"]
        for k, level in ((0, "dense"), (0, "standard"), (1, "standard"), (2, "standard"))
    ]
    if len(jobs) != 16:
        raise ValueError("Changed pilot")
    with ProcessPoolExecutor(16, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(solve, jobs))
    files = {v[0]: v[1] for v in results}
    err = [v[6] for v in results if v[6] is not None]
    seen = {(v[2], v[3], v[4]): v[5] for v in results}
    drift = {
        r["key"]: abs(seen[r["key"], 0, "standard"] - seen[r["key"], 0, "dense"])
        for r in book["pilot"]
    }
    record = dict(
        spec=PLAN,
        source=DESIGN,
        engine=ENGINE,
        program=q.digest(Path(__file__)),
        files=files,
        comparison=err,
        dense=drift,
        peak_kib=max(v[7] for v in results),
        cycles=max(v[8] for v in results),
        seconds=time.monotonic() - start,
        passed=len(files) == 16 and len(err) == 12 and max(err) <= 1.0e-3,
    )
    print(max(err), drift, record["seconds"], record["peak_kib"], record["cycles"], flush=True)
    print(q.write(folder / "index.json", record), flush=True)
    if not record["passed"]:
        raise ValueError("Unstable reference")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    probe(**vars(p.parse_args()))
