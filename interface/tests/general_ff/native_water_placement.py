"""Same LAMMPS input, same four ranks. Compare CPU placements with the 2137 prefix."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np

import native_rank_water as runner
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_water import overlap, results, series

PLACEMENTS = {"across": [26, 27, 40, 41], "one": [26, 27, 28, 31], "two": [40, 41, 44, 45]}
ORDER = ("across", "one", "two", "two", "one", "across")


def l3(core):
    path = Path(f"/sys/devices/system/cpu/cpu{core}/cache/index3/id")
    return int(path.read_text())


def run(a):
    root = a.root
    approval = read(root / "evidence/P.json", results.PERMITS["P"])
    binaries = [
        a.lmp,
        a.lmp.parent / "liblammps.so",
        a.mpx,
        a.mpx.parent.resolve().parent / "lib/libmpi.so.12",
    ]
    require(
        approval["driver"] == digest(Path(runner.__file__))
        and [digest(b) for b in binaries] == runner.PINS
        and approval["approved"]
        and approval["grid"] == 36
        and approval["ranks"] == 4,
        "Different MPI binary or approval",
    )
    a.proof = None
    source = series.reference(root, a.source, "P")
    (case,) = series.plan("P", "production", 36, 4, 2137)
    prod = a.main / "production" / case["name"]
    files = series.write(source, case, a.dest / "source")
    require(all(digest(prod / k) == v for k, v in files.items()), "Changed production inputs")
    trials = []
    values = {k: [] for k in PLACEMENTS}
    for j, kind in enumerate(ORDER):
        a.cores = PLACEMENTS[kind]
        cpus = [l3(c) for c in a.cores]
        require(
            set(a.cores) <= os.sched_getaffinity(0)
            and len(set(cpus)) == (2 if kind == "across" else 1),
            "Expected CPU placement is unavailable",
        )
        d = a.dest / f"{j:02d}-{kind}"
        current = series.write(source, case, d)
        require(files == current, "Non-deterministic export")
        code = d / "system.in"
        raw = code.read_text()
        require(raw.count("run 65536\n") == 1, "Unexpected schedule")
        code.write_text(raw.replace("run 65536\n", "run 256\n"))
        current["system.in"] = digest(code)
        row = dict(case, name=d.name, stage="placement", steps=256)
        runner.run_engine(a, row, d, current)
        log = (d / "log.lammps").read_bytes()
        data = overlap.same_rows(log, (prod / "log.lammps").read_bytes(), False)
        require(data["checked"] == 5 and data["through"] == 256, "Missing native thermo history")
        for file, (stride, n) in overlap.SAMPLES.items():
            match = overlap.same_dump(d / file, prod / file, stride, n, True)
            require(match["through"] == 256 // stride * stride, "Native coordinates changed")
        (t,) = re.findall(
            rb"Loop time of ([.0-9e+-]+) on 4 procs for 256 steps with 2187 atoms", log
        )
        seconds = float(t)
        require(np.isfinite(seconds) and seconds > 0, "Missing loop time")
        trials.append(
            dict(
                kind=kind,
                l3=cpus,
                cores=a.cores,
                seconds=seconds,
                status=digest(d / "status.json"),
                prefix=data,
            )
        )
        values[kind].append(seconds)
        print(kind, seconds, cpus, flush=True)
    times = {k: float(np.median(v)) for k, v in values.items()}
    matched = max(times["one"], times["two"]) <= 0.8 * times["across"]
    record = dict(
        inputs=files,
        trials=trials,
        times=times,
        permitted=matched,
        driver=digest(Path(__file__)),
        binary=runner.PINS,
        terms=digest(Path(overlap.__file__)),
        output=case["name"],
        spec=digest(Path(results.__file__).with_name("RECOVERY.md")),
    )
    print(record["permitted"], times, save(root / "records/placement.json", record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "main", "lmp", "mpx", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
