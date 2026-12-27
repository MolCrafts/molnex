"""Resume the unchanged PBE0 calculation, with per-minute CPU and memory telemetry."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import resource
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path

import challenge_qm
from challenge_qm import digest, evaluate

import qm_provenance
from production.quantum import PANELS, SCALES, audit, panels


def live_usage():
    """Only inspect child processes owned by this calculation."""
    ticks = 0
    rss = 0
    threads = 0
    procs = mp.active_children()
    for child in procs:
        try:
            line = Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()
        except (ProcessLookupError, FileNotFoundError):
            continue
        ticks += int(line[11]) + int(line[12])
        rss += int(line[21])
        threads += int(line[17])
    return dict(
        workers=len(procs),
        threads=threads,
        cpu_s=round(ticks / os.sysconf("SC_CLK_TCK"), 2),
        rss_gib=round(rss * os.sysconf("SC_PAGE_SIZE") / 2**30, 2),
    )


def compute(item):
    # PySCF is first imported by the worker after multiprocessing initialization.
    before = time.monotonic()
    result = evaluate(item)
    return (
        result["uid"],
        result["seconds"],
        result["newton"],
        round(time.monotonic() - before, 2),
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
    )


def incomplete(books, verified):
    items = []
    for name, book in books.items():
        for uid, row in book.items():
            if uid in verified["references"][name]:
                continue
            # Only the saved PBE0 results are used. The calculator returns a
            # post-save legacy source diagnostic that we deliberately discard.
            r = dict(row, reference=books["independent"][uid]["reference"])
            items.append((name, r))

    def work(t):
        return -sum(3 if z == 1 else 8 if z < 11 else 12 for z in t[1]["z"])

    items.sort(key=work)
    # Keep the largest systems early, with a few small controls to diagnose
    # startup latency. This order changes neither targets nor calculator.
    return items[-4:] + items[:-4]


def run(root, workers):
    start = time.monotonic()
    calculator = qm_provenance.writer(challenge_qm)
    if (
        version("pyscf") != "2.15.1"
        or not 1 <= workers <= 22
        or os.environ.get("OMP_NUM_THREADS") != "4"
    ):
        raise ValueError("Different calculation or resource budget")
    books = panels(root)
    verified = audit(root, books, partial=True, calculator=calculator)
    jobs = incomplete(books, verified)
    count = sum(len(book) for book in books.values())
    done = count - len(jobs)
    print(
        "begin",
        count,
        "complete",
        done,
        "workers",
        workers,
        "available",
        len(os.sched_getaffinity(0)),
        "threads",
        4,
        version("pyscf"),
        flush=True,
    )
    failures = []
    started = time.monotonic()
    last = started
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {
            pool.submit(compute, (root / name, r, 4, PANELS[name], SCALES)): (name, r["uid"])
            for name, r in jobs
        }
        print("submitted", len(pending), round(time.monotonic() - started, 2), flush=True)
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            now = time.monotonic()
            if now - last >= 59 or (last == started and now - started >= 28):
                print(
                    "resources",
                    round(now - started, 2),
                    done,
                    len(pending),
                    live_usage(),
                    flush=True,
                )
                last = now
            for future in ready:
                name, uid = pending.pop(future)
                try:
                    actual, seconds, newton, elapsed, peak = future.result()
                    if actual != uid:
                        raise ValueError("Wrong returned sample")
                    done += 1
                    print(
                        done,
                        round(now - started, 2),
                        name,
                        uid,
                        seconds,
                        newton,
                        elapsed,
                        peak,
                        flush=True,
                    )
                except Exception as exc:
                    failures.append((name, uid))
                    print("FAIL", name, uid, repr(exc), flush=True)
    if failures or done != count:
        raise ValueError(failures)
    details = audit(root, books, calculator=calculator)
    report = root / "cpu/references.json"
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(details, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(report)
    print("verified", details["stats"])
    print("complete", done, time.monotonic() - start, digest(report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=20)
    cfg = cli.parse_args()
    run(cfg.root, cfg.workers)
