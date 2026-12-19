"""Bounded single-card throughput and accuracy check on DES training geometries."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from generalization.density import evaluate, isolated
from generalization.dft import PILOT, method, versions

SINGLE = "af223a07640f0dbeb24e976fb9f0de9e3c957617887390d223da97e733bb2f08"
STASH = {}


def initialize(catalog=None):
    status = versions(True)
    import cupy as cp

    cp.get_default_memory_pool().set_limit(size=14 * 1024**3)
    if catalog is not None:
        STASH.update(catalog)
    return status


def run(ix):
    r, l, u = STASH[ix]
    output = evaluate(l, u, r["x"], method(), gpu=True)
    gc.collect()
    return output


def read(src, key):
    if hashlib.sha256(src.read_bytes()).hexdigest() != key:
        raise ValueError("Pilot source changed")
    return json.loads(src.read_bytes())


def calibrate(root, dest):
    data = read(root / "records/pilot.json", PILOT)["records"]
    base = read(root / "evidence/dft2.json", SINGLE)
    status = initialize()
    print(status, flush=True)
    if status != base["version"] or base["config"] != method():
        raise ValueError("Environment changed")
    first = []
    for i, old in enumerate(base["results"]):
        r = data[i]
        n, x, z = r["n"], np.array(r["x"]), r["z"]
        a = isolated(z[:n], x[:n] - x[0], method(), True)
        b = isolated(z[n:], x[n:] - x[n], method(), True)
        STASH[i] = r, a, b
        ans = run(i)
        ans["diff"] = ans["total"] - old["energy"]
        print(i, ans, flush=True)
        if abs(ans["diff"]) > 0.001:
            raise ValueError("Cached energy mismatch")
        first.append(ans)
    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()
    results = []
    # Each timing contains the same systems, interleaving large and small.
    # Exclude process start, kernel compilation and isolated-molecule SCF.
    indices = [6, 0, 2, 3, 5, 4, 1] * 2
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=ctx, initializer=initialize, initargs=(STASH,)) as pool:
        list(pool.map(run, [0, 2, 3, 6, 4, 5, 1, 3]))
        for count in [1, 2, 4]:
            t = time.monotonic()
            utc = time.time()
            out = []
            # Use a bounded queue. Replenish one worker per finished record.
            queue = iter(indices)
            active = {pool.submit(run, i): i for i in indices[:count]}
            for _ in range(count):
                next(queue)
            while active:
                from concurrent.futures import as_completed

                done = next(as_completed(active))
                idx = active.pop(done)
                report = done.result()
                nxt = next(queue, None)
                if nxt is not None:
                    active[pool.submit(run, nxt)] = nxt
                for name in ("energy", "total", "coulomb"):
                    if abs(report[name] - first[idx][name]) > 2e-6:
                        raise ValueError(("Nondeterminism", idx, name))
                out.append(dict(index=idx, **report))
            if sorted(v["index"] for v in out) != sorted(indices):
                raise ValueError("Incomplete pilot")
            duration = time.monotonic() - t
            info = dict(
                concurrency=count,
                frames=len(out),
                seconds=duration,
                rate=len(out) / duration,
                peak=max(v["reserved"] for v in out),
                start=utc,
                end=time.time(),
            )
            print(info, flush=True)
            results.append(dict(samples=out, **info))
    dest.write_text(
        json.dumps(
            dict(
                status=status,
                config=method(),
                validation=first,
                capacity=results,
                single=SINGLE,
                input=PILOT,
            ),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    calibrate(a.root, a.output)
