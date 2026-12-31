"""Run the fixed inputs for the single-host MPICH timing study with stock LAMMPS."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

from liquid_check import system as s
from nonbonded.identity import digest, read, save
from polar_liquid import matched

PLAN = "26e07965121d14a68e32d0600a5b0950198354a0dfcb084a525b9a0da89f4123"
LMP = "e7f9f0675b63d0ec9014ce93f8ae90f3794df40c8c9ffac26bae06601f9e69af"
LIB = "561f7f126f3d059ac83d395a9a1f9bcb5e86fdb9bca05fd911295aa67dfed4da"
MPX = "18e436afe968b4534a93555c10db82622375d3457f8827f9147d3f960e211a9e"
MPI = "ad61552225906fe1f388a398c7a32eb0f826973150dafa2011d6e9a012efb7d7"
ORDER = ((1, 2, 4), (1, 2, 4), (2, 4, 1), (4, 1, 2))


def edit(text, steps):
    for a, b in (
        ("dump oxy oxygen custom 256", "dump oxy oxygen custom 64"),
        ("dump audit all custom 4096", "dump audit all custom 64"),
        (f"restart 8192 restart.a restart.b\nrun {steps}\n", "run 64\n"),
    ):
        if text.count(a) != 1:
            raise ValueError("Changed source program")
        text = text.replace(a, b)
    return text


def inputs(a):
    h = matched.inputs(a.polar)
    z = s.reference(a.static, matched.validation.cells.RECORD)
    return {
        "S": (
            a.static / "simulation/spline-137",
            z["cases"]["spline-137"]["files"],
            s.LENGTH,
            z["cases"]["spline-137"]["q"],
        ),
        "P": (
            a.polar / "trial/matched/137-36",
            h["cases"]["137"]["files"] | {"system.key": h["grids"]["36"]},
            matched.END,
            h["q"],
        ),
    }


def execute(a, item, d, ranks):
    source, hashes, steps, q = item
    for name, v in hashes.items():
        if digest(source / name) != v:
            raise ValueError("Changed native file")
        if name == "system.in":
            (d / name).write_text(edit((source / name).read_text(), steps))
        else:
            shutil.copyfile(source / name, d / name)
    before = {name: digest(d / name) for name in hashes}
    prefix = a.mpx.parent.resolve().parent
    env = dict(
        PATH=f"{prefix}/bin:/usr/bin:/bin",
        HOME=str(d.resolve()),
        LD_LIBRARY_PATH=f"{a.lmp.parent}:{prefix}/lib",
        OMP_NUM_THREADS="1",
    )
    args = [str(a.mpx), "-launcher", "fork", "-bind-to", "none"]
    for j in range(ranks):
        if j:
            args.append(":")
        args.extend(
            [
                "-n",
                "1",
                "/usr/bin/taskset",
                "-c",
                str(10 + j),
                str(a.lmp),
                "-in",
                "system.in",
                "-screen",
                "none",
            ]
        )
    print(d, ranks, flush=True)
    start = time.monotonic()
    result = subprocess.run(args, env=env, cwd=d, capture_output=True, timeout=360)
    duration = time.monotonic() - start
    for key in ("stdout", "stderr"):
        (d / key).write_bytes(getattr(result, key))
    if result.returncode != 0:
        raise ValueError((d, result.returncode, result.stderr[-500:]))
    text = (d / "log.lammps").read_text()
    if (
        "WARNING:" in text
        or "ERROR:" in text
        or any(digest(d / name) != v for name, v in before.items())
    ):
        raise ValueError((d, "Engine issue or changed files"))
    for check in (
        "Total wall time:",
        f"on {ranks} procs for 64 steps with 2187 atoms",
        "Dangerous builds = 0",
    ):
        if check not in text:
            raise ValueError((d, check))
    if result.stderr.strip() or result.stdout.strip():
        raise ValueError((d, "Unexpected console output"))
    record = dict(
        native=hashes,
        inputs=before,
        seconds=duration,
        ranks=ranks,
        q=q,
        plan=PLAN,
        pins=[LMP, LIB, MPX, MPI],
        code=digest(Path(__file__)),
        files={k: digest(d / k) for k in ("log.lammps", "oxygen.dump", "frames.dump")},
    )
    print(d, round(duration, 4), save(d / "record.json", record), flush=True)


def run(a):
    if (
        digest(a.root / "evidence/spec.md") != PLAN
        or digest(a.lmp) != LMP
        or digest(a.lmp.parent / "liblammps.so") != LIB
        or digest(a.mpx) != MPX
        or digest(a.mpx.parent.resolve().parent / "lib/libmpi.so.12") != MPI
    ):
        raise ValueError("Unverified MPICH/LAMMPS or study")
    if not set(range(10, 14)) <= os.sched_getaffinity(0):
        raise ValueError("Missing CPU cores")
    if a.stage == "measure":
        proof = read(a.root / "evidence/preflight.json", a.proof)
        if (
            not a.proof
            or not proof["passed"]
            or proof["driver"] != digest(Path(__file__))
            or proof["plan"] != PLAN
        ):
            raise ValueError("Unverified MPI preflight")
    tables = inputs(a)
    for mode, item in tables.items():
        for n in [0] if a.stage == "preflight" else [1, 2, 3]:
            for ranks in ORDER[n]:
                d = a.root / "trial" / f"{mode}-{n}-{ranks}"
                d.mkdir()
                execute(a, item, d, ranks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "static", "polar", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=("preflight", "measure"))
    p.add_argument("--proof")
    run(p.parse_args())
