"""Require matching forces, energies and molecular pressure in both MPI builds."""

from __future__ import annotations

import argparse
from pathlib import Path

from fft_water import contract as c
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from polar_liquid import validation
from rank_water import audit, preflight, results, series


def pairs(mode, grid):
    for n in sorted({grid, 64}):
        yield from series.plan(mode, "pressure", n, 4)
        yield from series.plan(mode, "smoke", n, 4, 137)
    yield from series.plan(mode, "smoke", grid, 8, 137)


def compare(root, source, previous, old, new, mode, engine, permit):
    m = c.build(root, engine)
    proof = read(root / f"evidence/{mode}.json", permit)
    original = results.approval(previous, mode)
    grid = proof["grid"]
    require(
        proof["approved"]
        and proof["mode"] == mode
        and proof["driver"] == m["program"]
        and proof["native"] == m["fftw"]["native"]
        and proof["program"] == digest(preflight.__file__)
        and proof["audit"] == digest(audit.__file__)
        and proof["variants"] == digest(series.__file__)
        and proof["source"] == series.BASE
        and original["native"] == m["previous"]["native"]
        and original["driver"] == c.OLD_DRIVER
        and original["grid"] == grid,
        "Different program, backend, controls or grid",
    )
    inputs = series.reference(root, source, mode)
    rows = {}
    for case in pairs(mode, grid):
        name = case["name"]
        controls = []
        for j, (dest, run) in enumerate(((old, original), (new, proof))):
            path = dest / case["stage"] / name
            stage = read(path / "status.json", run["trials"][name]["status"])
            require(
                not j or (stage["engine"] == engine and stage["replay"] == c.PLAN),
                "Missing native identity",
            )
            obs, t, x, _ = audit.trial(inputs, dest, case, run["driver"], run["native"])
            require(obs == run["trials"][name], "Mismatched audit record")
            controls.append((t, x))
        (a, x), (b, y) = controls
        start = validation.sensitivity(a[0], b[0], x[0], y[0])
        endpoint = validation.sensitivity(a[-1], b[-1], x[-1], y[-1]) if case["steps"] else None
        rows[name] = dict(start=start, endpoint=endpoint)
    require(
        set(rows) == set(proof["trials"]) == set(original["trials"]), "Unmatched preflight inputs"
    )
    approved = all(row["start"]["passed"] for row in rows.values())
    summary = {}
    for k in ("start", "endpoint"):
        values = [r[k] for r in rows.values() if r[k] is not None]
        summary[k] = {
            q: max(s[q] for s in values) for q in ("energy_per_molecule", "pressure", "rms", "peak")
        }
    target = root / "evidence" / (("ready-" if approved else "different-") + mode + ".json")
    require(not target.exists(), "Existing assessment")
    print(
        summary,
        approved,
        save(
            target,
            dict(
                approved=approved,
                plan=c.PLAN,
                validator=digest(__file__),
                engine=engine,
                permit=permit,
                original=c.OLD_PERMITS[mode],
                mode=mode,
                checks=rows,
                worst=summary,
            ),
        ),
    )
    require(approved, "Cross-engine mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "previous", "old", "new"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=series.MODES)
    p.add_argument("engine")
    p.add_argument("permit")
    compare(**vars(p.parse_args()))
