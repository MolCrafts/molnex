"""Re-evaluate a saved rigid-water configuration through the pinned native executable."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import molpy as mp
import numpy as np

import native_rank_water as runner
import native_water_cores as placement
from fixed_fit.contract import require
from liquid_check import audit as checks
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from rank_water import audit, overlap, series
from water_terms import cases


def original(a):
    if a.failure:
        label = "P36-6-np4-1137.1"
        base = a.root / "interrupted" / label
        src = base / "original"
        index = base / "SHA256SUMS"
        require(digest(index) == a.token, "Unknown failure archive")
        frozen = {v: k for k, v in (s.split("  ", 1) for s in index.read_text().splitlines())}
        files = [
            *src.glob("*"),
            *(base / x for x in ("return_code", "archived_utc", "driver.log")),
        ]
        require(
            frozen == {str(f.relative_to(base)): digest(f) for f in files}, "Changed failed run"
        )
        rec = read(src / "status.json")
        require(
            not rec["pass_native"]
            and rec["exit"] == 6
            and rec["native"] == runner.PINS
            and rec["trial"]["name"] == label[:-2]
            and b"free(): invalid size" in (src / "stderr").read_bytes(),
            "Not a failed teardown",
        )
        return src, 65536, rec["inputs"], None
    h = read(a.root / "records/rebind.json", a.token)
    require(
        h["trial"] == "P36-6-np4-2137"
        and h["program"] == digest(placement.__file__)
        and h["after"] == list(placement.AFTER)
        and h["before"] == list(placement.BEFORE)
        and read(a.root / "records/placement.json", h["test"])["permitted"],
        "Unverified rebind",
    )
    return (
        a.archive / "production" / h["trial"],
        (h["prefix"]["through"] // 4096 + 1) * 4096,
        h["inputs"],
        h["prefix"],
    )


def snapshot(src, step, prefix):
    rows = overlap.thermo((src / "log.lammps").read_bytes())
    if prefix is not None:
        end = prefix["checked"]
        require(
            end == prefix["through"] // 64 + 1
            and len(rows) >= end
            and hashlib.sha256(b"\n".join(rows[:end])).hexdigest() == prefix["sha256"],
            "Changed thermo prefix",
        )
    require(
        step in range(4096, 65537, 4096) and len(rows) > step // 64, "Missing energy sample"
    )
    t = np.array(rows[step // 64].split(), dtype=float)
    require(step == t[0], "Wrong thermo step")
    # The seal covers the original bytes, including newlines. Interpret that
    # slice with exactly the same MolPy reader as an uninterrupted run.
    size = 9 + 3 * water.N
    i = step // 4096 * size
    raw = b"".join((src / "frames.dump").read_bytes().splitlines(keepends=True)[i : i + size])
    with mp.io.lammps.LammpsDumpReader(raw) as reader:
        require(len(reader) == 1, "Wrong atom frame")
        frame = checks.snapshot(reader[0], water.BOX, step)
    return t, frame, hashlib.sha256(raw).hexdigest()


def execute(a):
    require(
        len(a.token) == 64
        and [
            digest(p)
            for p in (
                a.lmp,
                a.lmp.parent / "liblammps.so",
                a.mpx,
                a.mpx.parent.resolve().parent / "lib/libmpi.so.12",
            )
        ]
        == runner.PINS
        and len(set(a.cores)) == 4
        and set(a.cores) <= os.sched_getaffinity(0),
        "Unrecognized MPI, engine or cores",
    )
    name = "failure-check" if a.failure else "rebind-check"
    out = a.root / "records" / (name + ".json")
    src, step, files, prefix = original(a)
    require(
        not out.exists()
        and set(files) == set(overlap.TEXT)
        and all(digest(src / k) == v for k, v in files.items()),
        "Changed inputs or previous record",
    )
    t, frame, stamp = snapshot(src, step, prefix)
    folder, path, coords = series.reference(a.root, a.source, "P")
    q = read(folder / "parameters.json")["templates"]["water"]["q"]
    control = checks.frame(frame, coords["initial"], t, q)
    xyz = frame[:, :, 4:7]
    xyz = xyz - np.floor(water.center(xyz) / water.BOX) * water.BOX
    updated = (folder, path, {"initial": xyz})
    (case,) = [
        c
        for c in series.plan("P", "pressure", 36, 4)
        if c["base"] == "initial" and c["probe"] == "base"
    ]
    dest = a.dest / case["stage"] / case["name"]
    a.proof = None
    inputs = series.write(updated, case, dest)
    runner.run_engine(a, case, dest, inputs)
    rec, u, x, _ = audit.trial(updated, a.dest, case, digest(runner.__file__), runner.PINS)
    delta = cases.mismatch(
        [cases.observation(u[0], x[0]), cases.observation(t, frame)], [1, -1]
    )
    require((delta <= cases.TOLERANCE).all(), "Failed native snapshot comparison")
    require(snapshot(src, step, prefix)[2] == stamp, "Stored snapshot changed")
    record = dict(
        trial=src.name if not a.failure else "P36-6-np4-1137",
        accepted_for_production=False if a.failure else None,
        source=a.token,
        step=step,
        frame=stamp,
        inputs=files,
        prefix=prefix,
        error=dict(
            zip(
                ("energy_per_water", "pressure_atm", "force_component"),
                delta.tolist(),
                strict=True,
            )
        ),
        tolerance=cases.TOLERANCE.tolist(),
        geometry=control,
        native=rec,
        program=digest(__file__),
    )
    print(record["error"], save(out, record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "archive", "dest", "lmp", "mpx"):
        p.add_argument(key, type=Path)
    p.add_argument("token")
    p.add_argument("--cores", nargs=4, type=int, required=True)
    p.add_argument("--failure", action="store_true")
    execute(p.parse_args())
