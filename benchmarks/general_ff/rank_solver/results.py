"""Read the actual engine outputs, verify the paired comparisons and summarize timings."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import run_with_molpy

from nonbonded.identity import digest, read, save
from rank_box import audit, reader
from rank_solver import basis

PILOT = "e893ab2efd8777c0e10acb1f2007104237e9c8540fda20ca6c454e126c2b63f7"
HASHES = {
    "water": "b4323acd2c86bd5030144a7b40370ac51322a6d0427b7e5bff7263c5bc27a054",
    "mix": "10f7027f37ef9e3ca2df9a9172593df1eb3524d13e5ec782fd7683c57dee7cdb",
}


def valid(report, frames):
    e = report["errors"]
    if set(e) != set(audit.LIMITS) or report["frames"] != frames:
        raise ValueError("Incomplete trajectory checks")
    passed = all(0 <= e[k] < bound for k, bound in audit.LIMITS.items())
    if report["passed"] != passed:
        raise ValueError("Inconsistent numerical gate")
    return passed


def compare(series, ref):
    if len(series) != 3 or len(ref) != 3:
        raise ValueError("Need three paired replications")
    costs = [x["timing"]["step_ms"] for x in series]
    strict = [x["timing"]["step_ms"] for x in ref]
    ratios = [a / b for a, b in zip(strict, costs, strict=True)]
    good = all([valid(x["report"], 17) for x in series])
    return dict(
        passed=good,
        faster=median(costs) < median(strict),
        step_ms=median(costs),
        ratio=median(ratios),
        low=min(ratios),
        high=max(ratios),
        medians_s={
            k: median(x["timing"][k] for x in series)
            for k in ("Mpole", "Polar", "Induce", "seconds")
        },
        max_errors={k: max(x["report"]["errors"][k] for x in series) for k in audit.LIMITS},
    )


def recommend(metrics):
    if set(metrics) != set(basis.BOXES) or any(
        set(m) != set(metrics["water"]) for m in metrics.values()
    ):
        raise ValueError("Incomparable boxes")
    result = {}
    for branch, ref in basis.REFERENCE.items():
        if not all(m[ref]["passed"] for m in metrics.values()):
            raise ValueError("Strict control failed")
        pool = {
            k: min(m[k]["ratio"] for m in metrics.values())
            for k in sorted(metrics["water"])
            if k.startswith(branch)
            and all(m[k]["passed"] and m[k]["faster"] for m in metrics.values())
        }
        result[branch] = max(pool, key=pool.get) if pool else None
    return result


def inspect_row(ctx, verified, scratch, src, run, box, k, row, point):
    name = box + "-60A-" + k[0]
    deck, params, _ = basis.stage(ctx.source, verified, scratch, box, k, point)
    if (
        read(src / "deck.json", row["inputs"]) != deck
        or digest(scratch / "deck.json") != row["inputs"]
        or any(h != digest(d / f) for d in (src, run) for f, h in deck["files"].items())
        or row["outputs"]
        != {f: digest(run / f) for f in ("log.lammps", "summary.json", "frames.dump")}
    ):
        raise ValueError("Unmatched deck or output")
    if not point and k == basis.REFERENCE[k[0]]:
        strict = ctx.source / "box" / name
        if (
            read(strict / "deck.json") != deck
            or read(strict / "report.json")["dump"] != row["outputs"]["frames.dump"]
        ):
            raise ValueError("Strict controls differ from 61")
    _, _, thermo, elapsed = reader.frames(run, deck, params)
    np.testing.assert_array_equal(thermo, row["thermo"])
    summary = read(run / "summary.json")
    if (
        summary["inputs"] != deck["files"]
        or summary["steps"] != deck["steps"]
        or summary["frames"] != len(thermo)
        or basis.timing((run / "log.lammps").read_text(), deck["steps"], elapsed) != row["timing"]
    ):
        raise ValueError("Invalid timings or engine results")
    return valid(row["report"], 1 if point else 17)


def review(ctx):
    verified = basis.validate(ctx.root, ctx.source, ctx.evidence)
    sig = basis.signature(ctx.driver, Path(run_with_molpy.__file__), ctx.binary)
    p = ctx.work / "pilot1"
    plan = read(p / "index.json", PILOT)
    singles = plan["records"]
    if plan["signature"] != sig or plan["task"] != "pilot" or set(singles) != set(basis.SETTINGS):
        raise ValueError("Pilot signature")
    out = {}
    rows = []
    cpus = {}
    with TemporaryDirectory() as tmp:
        for k, trial in singles.items():
            status = []
            for box in basis.FORMS:
                path = Path(k) / box
                status.append(
                    inspect_row(
                        ctx,
                        verified,
                        Path(tmp) / path,
                        p / "inputs" / path,
                        p / "runs" / path,
                        box,
                        k,
                        trial["boxes"][box],
                        True,
                    )
                )
            if trial["passed"] != (all(status) and "error" not in trial["symmetry"]):
                raise ValueError("Inconsistent single point gate")
        cases = [k for k, v in singles.items() if v["passed"]]
        order = basis.plan(cases)
        for box in basis.BOXES:
            d = ctx.work / (box + "1")
            timed = read(d / "index.json", HASHES[box])
            trials = timed["records"]
            if (
                timed["signature"] != sig
                or timed["task"] != box
                or timed["pilot"] != PILOT
                or set(trials) != set(cases)
            ):
                raise ValueError("Unmatched timing protocol")
            (cpus[box],) = timed["cpu"]
            for i, keys in enumerate(order):
                for pos, k in enumerate(keys):
                    path = Path(str(i)) / k
                    run = d / "runs" / path
                    row = trials[k][i]
                    if row != read(run / "result.json"):
                        raise ValueError("Run absent from the log")
                    inspect_row(
                        ctx,
                        verified,
                        Path(tmp) / box / path,
                        d / "inputs" / k,
                        run,
                        box,
                        k,
                        row,
                        False,
                    )
                    np.testing.assert_array_equal(
                        row["thermo"][0], singles[k]["boxes"][box]["thermo"][0]
                    )
                    first = trials[k][0]
                    same = bool(
                        i
                        and first["outputs"]["frames.dump"] == row["outputs"]["frames.dump"]
                        and first["thermo"] == row["thermo"]
                    )
                    if same != row["reused"] or (same and row["report"] != first["report"]):
                        raise ValueError("Inconsistent reuse")
                    rows.append(
                        dict(
                            box=box,
                            logical_cpu=cpus[box],
                            repeat=i + 1,
                            position=pos + 1,
                            setting=k,
                            **row["timing"],
                            reused=same,
                            passed=row["report"]["passed"],
                            **row["report"]["errors"],
                            dump=row["outputs"]["frames.dump"],
                        )
                    )
            out[box] = {k: compare(v, trials[basis.REFERENCE[k[0]]]) for k, v in trials.items()}
    if len(set(cpus.values())) != len(cpus):
        raise ValueError("Shared logical CPU")
    target = ctx.root / "records"
    with (target / "timings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rec = recommend(out)
    print(rec)
    return save(
        target / "results.json",
        dict(
            signature=sig,
            analysis=digest(Path(__file__)),
            pilot=PILOT,
            inputs=HASHES,
            limits=audit.LIMITS,
            summaries=out,
            preferred=rec,
            timings=digest(target / "timings.csv"),
            runs=len(rows),
            replicated=sum(r["reused"] for r in rows),
            pilot_max={
                k: max(
                    s["report"]["errors"][k] for v in singles.values() for s in v["boxes"].values()
                )
                for k in audit.LIMITS
            },
            symmetry={k: v["symmetry"] for k, v in singles.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "evidence", "binary", "work", "driver"):
        p.add_argument(k, type=Path)
    print(review(p.parse_args()))
