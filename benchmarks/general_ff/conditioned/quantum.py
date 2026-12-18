"""Independently generate QM labels for the preselected 528 held-out scaffolds."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from challenge_qm import BASIS, digest, evaluate


def run(folder, workers, threads):
    file = folder / "panel.json"
    stamp = digest(file)
    panel = json.loads(file.read_bytes())
    rows = panel["records"]
    if (
        stamp != "f240742e53288bd99a2b446a8b28dea0929e05fd5ee5e2cfdcc0e26079844aea"
        or stamp != (folder / "panel.sha256").read_text().split()[0]
        or digest(folder / "points.npz") != panel["points_sha256"]
        or digest(folder / "selection.json") != panel["selection"]
        or panel["grid_level"] != 4
        or panel["basis"] != BASIS
        or len(rows) != 528
        or len({v["group"] for v in rows}) != 528
        or sorted(Counter(r["band"] for r in rows).values()) != [16] * 6 + [144] * 3
    ):
        raise ValueError("Panel mismatch")
    primary = [r for r in rows if r["band"].startswith("medium_")]
    stress = [r for r in rows if not r["band"].startswith("medium_")]

    def cost(v):
        return -sum(3 if z == 1 else 8 if z < 11 else 12 for z in v["z"])

    # Front-load the most expensive systems within each independently reported set.
    order = sorted(primary, key=cost) + sorted(stress, key=cost)
    start = time.monotonic()
    failures = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = {
            pool.submit(evaluate, (folder, r, threads, stamp, panel["scales"])): r["uid"]
            for r in order
        }
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                r = f.result()
                print(
                    i,
                    round(time.monotonic() - start, 2),
                    r["uid"],
                    r.get("band", "cached"),
                    r.get("seconds", 0),
                    r.get("newton", False),
                    flush=True,
                )
            except Exception as e:
                failures.append(jobs[f])
                print("FAIL", jobs[f], repr(e), flush=True)
    if failures:
        raise ValueError(failures)
    print("complete", len(rows), time.monotonic() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    run(a.folder, a.workers, a.threads)
