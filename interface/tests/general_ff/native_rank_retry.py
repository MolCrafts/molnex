"""Keep the failed GEAR pilot separate from the fixed no-predictor qualification."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import native_rank_speed as driver
from nonbonded.identity import digest, read, save
from rank_speed import audit, series

PLAN = "f421c937f075878afea983fb6ff8d442286a68897807a2e65a94a0de151e7e04"
FIRST = "a2fa8b4b0d4182f85757ecad92354b3d1bf42721534f3e5156fa33327d2249c2"
PILOT = "6005e98bf35928ebd3104eea80881df36df4ff155bd9f00cdfbf99bc3b27fa24"
FAILED = "r2-P-1137-np4-36-gear"
CHOICES = {"r0-S": "strict", "r2-S": "36-default", "r2-P": "36-default"}


def validate(a):
    if digest(a.root / "evidence/recovery.md") != PLAN or not set(
        range(10, 14)
    ) <= os.sched_getaffinity(0):
        raise ValueError("Missing approval or CPU affinity")
    stage = read(a.root / "evidence/time1.json", FIRST)
    source = read(a.dest.parent / "time1/index.json", stage["index"])
    records = source["records"]
    if [k for k, t in records.items() if not t["passed"]] != [FAILED] or stage["passed"]:
        raise ValueError("Unexpected failed case")
    pilot = read(a.root / "evidence/pilot3.json", PILOT)
    if not pilot["passed"] or not all(
        pilot["records"][series.trial(m, c, 137, 4)["name"]]["passed"] for m, c in CHOICES.items()
    ):
        raise ValueError("Invalid control")
    if (
        source["software"] != [driver.LMP, driver.LIB, driver.MPX, driver.MPI]
        or digest(a.lmp) != driver.LMP
        or digest(a.lmp.parent / "liblammps.so") != driver.LIB
        or digest(a.mpx) != driver.MPX
        or digest(a.mpx.parent.resolve().parent / "lib/libmpi.so.12") != driver.MPI
        or digest(Path(series.__file__)) != source["series"]
        or digest(Path(driver.__file__)) != source["driver"]
        or digest(Path(audit.__file__)) != stage["audit"]
    ):
        raise ValueError("Unpinned package")
    return source, series.roster(a.source, a.original)


def run(a):
    first, base = validate(a)
    a.dest.mkdir()
    trace = {}
    locked = a.dest.parent / "time1" / FAILED
    jobs = (
        [(j, first["records"][FAILED]["trial"]) for j in ("again1", "again2")]
        if a.test == "diagnosis"
        else [
            (t["name"], t)
            for s in series.SEEDS
            for m in series.MODES
            for t in [series.trial(m, CHOICES[m], s, 4)]
        ]
    )
    for name, t in jobs:
        print("start", name, flush=True)
        folder = a.dest / name
        row = base[t["source"]]
        if a.test == "diagnosis":
            for k, v in series.content(a.source, row, t["config"]).items():
                if (locked / k).read_bytes() != v:
                    raise ValueError("Different reproduction input")
        rec = driver.run(a, folder, t, row)
        obs = dict(trial=t, **rec)
        if rec["passed"]:
            ref = audit.readout(
                a.source / "timed1" / t["source"], series.trial(t["mode"], "strict", t["seed"], 1)
            )
            obs.update(audit.comparison(audit.readout(folder, t), ref))
        trace[name] = obs
        save(folder / "record.json", obs)
        print(name, obs.get("cpu"), obs.get("passed"), str(obs.get("error", ""))[:100], flush=True)
    passed = all(x["passed"] for x in trace.values())
    free = all(x.get("cpu", 0) >= audit.CPU for x in trace.values())
    pilot = a.test == "pilot"
    record = dict(
        spec=series.SPEC,
        series=digest(Path(series.__file__)),
        phase=a.test,
        original=FIRST,
        preflight=PILOT,
        runner=digest(Path(__file__)),
        driver=first["driver"],
        audit=digest(Path(audit.__file__)),
        additional=PLAN,
        cpu=free,
        numerical=passed,
        records=trace,
        choice=CHOICES if pilot else None,
        passed=pilot and free and passed and len(trace) == 9,
    )
    print(save(a.root / "evidence" / (a.dest.name + ".json"), record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "original", "source", "dest", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("test", choices=("diagnosis", "pilot"))
    run(p.parse_args())
