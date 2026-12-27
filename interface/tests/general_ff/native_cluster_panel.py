"""Bounded, independent serial LAMMPS processes for the fixed 514-by-12 panel."""

from __future__ import annotations

import argparse
import contextlib
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

import native_rank_cluster as pilot
import native_rank_probe
from native_rank import contact, selection
from nonbonded.identity import digest, read, save
from rank_cluster import export, panel


def replay(a, worker, tasks):
    torch.set_num_threads(1)
    records = {}
    with (a.path / f"worker{worker}.log").open("x") as stream, contextlib.redirect_stdout(stream):
        for (mode, elements), batch in tasks:
            start = time.monotonic()
            model = None
            for name, num, req, target in batch:
                entry = a.path / name
                entry.mkdir()
                try:
                    cfg, items, active = export.decode(req)
                    if tuple(active) != elements:
                        raise ValueError("Incorrect shard set")
                    if model is None:
                        info = selection.plan(a.weights, cfg, active)
                        model = selection.load(a.weights, info)
                    proof = pilot.run_case(entry, a.binary, req, items, model, info, target)
                except (
                    ValueError,
                    AssertionError,
                    RuntimeError,
                    FloatingPointError,
                    np.linalg.LinAlgError,
                ) as exc:
                    proof = dict(passed=False, error=str(exc)[-1400:])
                    print("FAILED", name, str(exc)[-480:], flush=True)
                records[name] = dict(number=num, mode=mode, **proof)
            del model
            print(
                "processed",
                len(records),
                mode,
                "batch",
                len(batch),
                "seconds",
                round(time.monotonic() - start, 3),
                flush=True,
            )
    return worker, save(a.path / f"worker{worker}.json", records)


def evaluate(a):
    if (
        digest(a.binary) != native_rank_probe.SERIAL
        or digest(a.root / "evidence/protocol.md") != export.SPEC
        or not 1 <= a.workers <= 6
    ):
        raise ValueError("Unexpected prerequisites")
    stamp = read(a.pilot / "index.json", a.sha)
    code = pilot.sources()
    main = digest(Path(__file__))
    module = digest(Path(pilot.__file__))
    if (
        stamp["phase"] != "pilot"
        or len(stamp["records"]) != 126
        or stamp["sources"] != code
        or stamp["program"] != module
        or stamp["spec"] != export.SPEC
        or stamp["study"] != contact.STUDY
        or not all(x["passed"] for x in stamp["records"].values())
    ):
        raise ValueError("Pilot did not pass under identical code")
    torch.set_num_threads(1)
    cases = panel.load(a.rank, a.contacts)
    batches = {}
    for name, num, mode, req, target in panel.requests(cases, "all"):
        elements = tuple(sorted(set(cases[num][0]["z"])))
        batches.setdefault((mode, elements), []).append((name, num, req, target))
    assignments = [[] for _ in range(a.workers)]
    size = [0] * a.workers

    def cost(pair):
        (mode, _), batch = pair
        return 1 + sum(len(cases[n][0]["z"]) ** 2 for _, n, _, _ in batch) * (
            0.1 if mode.startswith("a") else 1.0
        )

    for pair in sorted(batches.items(), key=cost, reverse=True):
        k = min(range(len(size)), key=size.__getitem__)
        assignments[k].append(pair)
        size[k] += cost(pair)
    a.path.mkdir()
    print(len(batches), size, flush=True)
    shards = {}
    results = {}
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        tasks = [pool.submit(replay, a, i, batch) for i, batch in enumerate(assignments)]
        for future in as_completed(tasks):
            k, h = future.result()
            shards[k] = h
            rows = read(a.path / f"worker{k}.json", h)
            if set(rows) & set(results):
                raise ValueError("Duplicate native calculation")
            print(
                "finished worker",
                k,
                len(rows),
                "failures",
                sum(not r["passed"] for r in rows.values()),
                flush=True,
            )
            results.update(rows)
    if (
        code != pilot.sources()
        or main != digest(Path(__file__))
        or module != digest(Path(pilot.__file__))
    ):
        raise ValueError("Changed execution")
    print(
        save(
            a.path / "index.json",
            dict(
                phase="all",
                spec=export.SPEC,
                study=contact.STUDY,
                pilot=a.sha,
                program=module,
                scheduler=main,
                sources=code,
                binary=digest(a.binary),
                shards=shards,
                records=results,
            ),
        )
    )
    if len(results) != 6168 or not all(r["passed"] for r in results.values()):
        raise ValueError("Review exceptions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "rank", "contacts", "weights", "binary", "path", "pilot"):
        p.add_argument(name, type=Path)
    p.add_argument("sha")
    p.add_argument("--workers", type=int, default=4)
    evaluate(p.parse_args())
