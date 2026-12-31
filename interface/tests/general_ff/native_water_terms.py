"""Submit zero-step pressure diagnostics to the same MPI LAMMPS as experiment 66."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import native_rank_water as native
from nonbonded.identity import digest, read, save
from rank_water import audit, series
from water_terms import cases


def check(a):
    a.driver = digest(native.__file__)
    a.pins = native.PINS
    binaries = (
        a.lmp,
        a.lmp.parent / "liblammps.so",
        a.mpx,
        a.mpx.parent.resolve().parent / "lib/libmpi.so.12",
    )
    if (
        len(a.cores) != 4
        or len(set(a.cores)) != 4
        or not set(a.cores) <= os.sched_getaffinity(0)
        or [digest(p) for p in binaries] != a.pins
    ):
        raise ValueError("Wrong executable or CPU allocation")
    header = dict(
        program=digest(__file__),
        driver=a.driver,
        native=a.pins,
        variants=digest(cases.__file__),
        parent=series.BASE,
        spec=cases.SPEC,
    )
    if a.sample != cases.PILOT:
        pilot = read(a.root / "records/warm.json", a.proof)
        if (
            not a.proof
            or pilot["header"] != header
            or len(pilot["rows"]) != 1
            or not pilot["verified"]
            or not a.origin
            or a.seed is None
        ):
            raise ValueError("Require approved pilot and trajectory")
    elif a.proof:
        raise ValueError("Cannot reuse a pilot")
    return header


def run(a):
    header = check(a)
    refs = cases.decks(a)
    rows = {}
    tag = a.sample if a.seed is None else f"{a.sample}-{a.seed}"
    for slot, xyz, controls in cases.sample(a, refs):
        data = {}
        status = {}
        for key in cases.VARIANTS:
            with tempfile.TemporaryDirectory() as td:
                inputs, c = cases.variant(refs, key, slot, xyz, Path(td))
                dest = a.dest / c["stage"] / c["name"]
                if not (dest / "status.json").is_file():
                    files = series.write(inputs, c, dest)
                    native.run_engine(a, c, dest, files)
                rec, t, x, _ = audit.trial(inputs, a.dest, c, a.driver, a.pins, a.proof)
            status[key] = rec["status"]
            data[key] = cases.observation(t[0], x[0])
        verified = cases.validate(data, controls)
        rows[slot] = dict(
            status=status,
            checks=verified,
            data=cases.compact(data),
            control=cases.compact(controls),
        )
        print("verified", slot, verified, flush=True)
    if len(rows) != (1 if a.sample == cases.PILOT else 8):
        raise ValueError("Incomplete trajectory")
    record = dict(
        header=header,
        sample=a.sample,
        seed=a.seed,
        pilot=a.proof,
        origin=a.origin,
        rows=rows,
        verified=True,
    )
    print(save(a.root / "records" / (tag + ".json"), record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "source", "archive", "dest", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("sample", choices=(cases.PILOT, "S", "P"))
    p.add_argument("--cores", nargs=4, type=int, required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--origin")
    p.add_argument("--proof")
    run(p.parse_args())
