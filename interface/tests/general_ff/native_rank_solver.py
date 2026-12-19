"""Run the registered 60A solver comparisons via MolPy's external LAMMPS engine."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

import run_with_molpy
from native_shef import SERIAL
from nonbonded.identity import digest, read, save
from rank_box import audit, reader
from rank_solver import basis


def test_case(ctx, deck, params, start, src, run, previous=None):
    run_with_molpy.run(src, run, str(ctx.binary))
    obs = reader.frames(run, deck, params)
    logfile = run / "log.lammps"
    stats = basis.timing(logfile.read_text(), deck["steps"], obs[-1])
    hashes = {f: digest(run / f) for f in ("log.lammps", "frames.dump", "summary.json")}
    if (
        previous is not None
        and previous["outputs"]["frames.dump"] == hashes["frames.dump"]
        and np.array_equal(previous["thermo"], obs[2])
    ):
        report = previous["report"]
        arrays = None
        reused = True
    else:
        report, arrays = audit.compute(params, start, obs, False)
        reused = False
    if report["frames"] != deck["steps"] // deck["save_every"] + 1:
        raise ValueError("Missing frames")
    return dict(
        report=report,
        thermo=obs[2].tolist(),
        timing=stats,
        outputs=hashes,
        reused=reused,
        inputs=digest(src / "deck.json"),
    ), arrays


def pilot(ctx, archive):
    records = {}
    for case in basis.SETTINGS:
        results = {}
        frames = {}
        for box in basis.FORMS:
            src = ctx.dest / "inputs" / case / box
            run = ctx.dest / "runs" / case / box
            deck, prm, start = basis.stage(ctx.source, archive, src, box, case, True)
            row, arrays = test_case(ctx, deck, prm, start, src, run)
            results[box] = row
            frames[box + "-r2-" + case[0]] = (arrays, prm)
        passed = all(z["report"]["passed"] for z in results.values())
        try:
            sym = audit.symmetry(frames, ("r2-" + case[0],))
        except ValueError as exc:
            if not str(exc).startswith("('Permutation or translation'"):
                raise
            passed = False
            sym = dict(error=str(exc))
        records[case] = dict(passed=passed, boxes=results, symmetry=sym)
        print(
            "pilot",
            case,
            passed,
            *[
                round(max(v["report"]["errors"][k] for v in results.values()), 9)
                for k in ("site", "total")
            ],
            flush=True,
        )
    return records


def benchmark(ctx, archive, signature):
    if not ctx.plan or not ctx.token or len(ctx.token) != 64:
        raise ValueError("A verified pilot is required")
    p = read(ctx.plan, ctx.token)
    if (
        p["signature"] != signature
        or p["task"] != "pilot"
        or set(p["records"]) != set(basis.SETTINGS)
    ):
        raise ValueError("Changed solver or incomplete plan")
    cases = [k for k, v in p["records"].items() if v["passed"]]
    order = basis.plan(cases)
    staged = {}
    for k in cases:
        src = ctx.dest / "inputs" / k
        staged[k] = basis.stage(ctx.source, archive, src, ctx.task, k, False)
    results = {}
    for i, keys in enumerate(order):
        for k in keys:
            src = ctx.dest / "inputs" / k
            run = ctx.dest / "runs" / str(i) / k
            deck, prm, start = staged[k]
            previous = results[k][0] if i else None
            row, _ = test_case(ctx, deck, prm, start, src, run, previous)
            np.testing.assert_array_equal(
                row["thermo"][0], p["records"][k]["boxes"][ctx.task]["thermo"][0]
            )
            results.setdefault(k, []).append(row)
            save(run / "result.json", row)
            print(
                "timed",
                ctx.task,
                i,
                k,
                row["report"]["passed"],
                row["timing"]["step_ms"],
                row["timing"]["cpu"],
                flush=True,
            )
    return results


def main(a):
    torch.set_num_threads(1)
    if digest(a.binary) != SERIAL or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Expected the pinned serial binary and one logical CPU")
    archive = basis.validate(a.root, a.source, a.evidence)
    sign = basis.signature(Path(__file__), Path(run_with_molpy.__file__), a.binary)
    a.dest.mkdir()
    records = pilot(a, archive) if a.task == "pilot" else benchmark(a, archive, sign)
    if sign != basis.signature(Path(__file__), Path(run_with_molpy.__file__), a.binary):
        raise ValueError("Changed runner")
    print(
        save(
            a.dest / "index.json",
            dict(
                task=a.task,
                cpu=list(os.sched_getaffinity(0)),
                pilot=a.token,
                signature=sign,
                records=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "evidence", "binary", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("task", choices=("pilot", *basis.BOXES))
    p.add_argument("--plan", type=Path)
    p.add_argument("--token")
    main(p.parse_args())
