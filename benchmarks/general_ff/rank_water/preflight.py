"""Require rigid finite differences, MPI agreement and identical source files."""

from __future__ import annotations

import argparse
from pathlib import Path

from nonbonded.identity import digest, save
from polar_liquid import mpi, validation
from rank_water import audit, series


def run(root, source, dest, driver, mode, grid, pins):
    d = digest(driver)
    inputs = series.reference(root, source, mode)
    if len(pins) != 4 or grid not in series.GRIDS:
        raise ValueError("Bad engine or grid")
    stats = {}

    def test(c):
        rec = audit.trial(inputs, dest, c, d, pins)
        stats[c["name"]] = rec[0]
        return rec

    approved = True

    def compare(a, b):
        return validation.sensitivity(a[1][0], b[1][0], a[2][0], b[2][0])

    numerics = {}
    strict = {}
    for g in dict.fromkeys([64, grid]):
        results = {}
        rows = {
            (case["base"], case["probe"]): test(case)
            for case in series.plan(mode, "pressure", g, 4)
        }
        for start in series.STARTS:
            group = {key: rows[start, key] for key in series.SHIFTS}
            base = group["base"]
            checks = audit.boundary(group)
            diff = compare(base, strict.setdefault(start, base))
            results[start] = dict(derivatives=checks, solver=diff)
            passed = checks["passed"] and diff["passed"]
            approved = approved and passed
            print(
                g,
                start,
                checks["pressure"]["error"],
                checks["force"],
                checks["torque"],
                diff,
                flush=True,
            )
        numerics[str(g)] = results
    smoke = {}
    refs = {}
    for g, n in dict.fromkeys([(64, 4), (grid, 4), (grid, 8)]):
        (row,) = series.plan(mode, "smoke", g, n, 137)
        a = test(row)
        refs[g, n] = a
        diff = compare(a, refs[64, 4])
        ok = a[0]["stable"] and diff["passed"]
        approved = approved and ok
        smoke[row["name"]] = dict(solver=diff, passed=ok, ms=a[0]["step_ms"])
    _, t, x, _ = refs[grid, 4]
    _, u, y, _ = refs[grid, 8]
    delta = mpi.compare(t, u, x, y)
    approved = approved and delta["passed"]
    ranks = min(series.COUNTS, key=lambda n: refs[grid, n][0]["step_ms"])
    print(smoke, delta, ranks, flush=True)
    report = dict(
        approved=approved,
        mode=mode,
        source=series.BASE,
        plan=series.prepare.SPEC,
        driver=d,
        variants=digest(Path(series.__file__)),
        native=pins,
        program=digest(Path(__file__)),
        audit=digest(Path(audit.__file__)),
        grid=grid,
        ranks=ranks,
        pressure=numerics,
        short=smoke,
        parallel=delta,
        trials=stats,
    )
    proof = root / "evidence" / (mode + ".json" if approved else f"failed-{mode}{grid}.json")
    print(save(proof, report))
    if not approved:
        raise ValueError("No permit")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest", "driver"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=series.MODES)
    p.add_argument("grid", type=int)
    p.add_argument("pins", nargs=4)
    run(**vars(p.parse_args()))
