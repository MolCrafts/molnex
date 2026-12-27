"""Launch unmodified, local MPI LAMMPS on the frozen S2/P2 water inputs."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

from native_water_mpi import LIB, LMP, MPI, MPX
from nonbonded.identity import digest, read, save
from rank_water import series

PINS = [LMP, LIB, MPX, MPI]


def run_engine(a, case, dest, files):
    prefix = a.mpx.parent.resolve().parent
    env = dict(
        PATH=f"{prefix}/bin:/usr/bin:/bin",
        HOME=str(dest.resolve()),
        LD_LIBRARY_PATH=f"{a.lmp.parent}:{prefix}/lib",
        OMP_NUM_THREADS="1",
    )
    cmd = [str(a.mpx), "-launcher", "fork", "-bind-to", "none"]
    for i, core in enumerate(a.cores):
        if i:
            cmd.append(":")
        cmd.extend(
            [
                "-n",
                "1",
                "/usr/bin/taskset",
                "-c",
                str(core),
                str(a.lmp),
                "-in",
                "system.in",
                "-screen",
                "none",
            ]
        )
    start = time.monotonic()
    print(case["name"], "start", flush=True)
    p = subprocess.run(cmd, cwd=dest, env=env, capture_output=True)
    elapsed = time.monotonic() - start
    (dest / "stdout").write_bytes(p.stdout)
    (dest / "stderr").write_bytes(p.stderr)
    log = dest / "log.lammps"
    text = log.read_text() if log.exists() else ""
    expected = ["frames.dump", "oxygen.dump", "log.lammps"]
    if case["stage"] == "production":
        expected.extend(["restart.a", "restart.b"])
    ok = (
        not p.returncode
        and not p.stderr.strip()
        and not p.stdout.strip()
        and "ERROR:" not in text
        and "WARNING:" not in text
        and "Dangerous builds = 0" in text
        and f"on {case['ranks']} procs for {case['steps']} steps with 2187 atoms" in text
        and text.splitlines()[-1].startswith("Total wall time:")
        and all((dest / k).exists() and (dest / k).stat().st_size > 0 for k in expected)
        and all(digest(dest / k) == v for k, v in files.items())
    )
    result = dict(
        pass_native=ok,
        trial=case,
        cores=a.cores,
        seconds=elapsed,
        exit=p.returncode,
        native=PINS,
        inputs=files,
        source=series.BASE,
        plan=series.prepare.SPEC,
        program=digest(Path(__file__)),
        variants=digest(Path(series.__file__)),
        approval=a.proof,
        outputs={k: digest(dest / k) for k in expected if (dest / k).exists()},
    )
    stamp = save(dest / "status.json", result)
    if not ok:
        raise ValueError((dest, p.returncode, text[-700:], p.stderr[-500:]))
    print(case["name"], round(elapsed, 3), stamp, flush=True)


def execute(a):
    if (
        [
            digest(f)
            for f in (
                a.lmp,
                a.lmp.parent / "liblammps.so",
                a.mpx,
                a.mpx.parent.resolve().parent / "lib/libmpi.so.12",
            )
        ]
        != PINS
        or len(set(a.cores)) != len(a.cores)
        or not set(a.cores) <= os.sched_getaffinity(0)
    ):
        raise ValueError("Unsupported MPI/LAMMPS installation or CPU placement")
    ranks = len(a.cores)
    inputs = series.reference(a.root, a.source, a.mode)
    if a.stage == "production":
        h = read(a.root / f"evidence/{a.mode}.json", a.proof)
        if (
            not a.proof
            or not h["approved"]
            or h["source"] != series.BASE
            or h["mode"] != a.mode
            or h["driver"] != digest(Path(__file__))
            or h["variants"] != digest(Path(series.__file__))
            or a.grids != [h["grid"]]
            or ranks != h["ranks"]
        ):
            raise ValueError("Require successful branch-specific preflight")
    elif a.proof:
        raise ValueError("No production permit needed")
    for grid in a.grids:
        for row in series.plan(a.mode, a.stage, grid, ranks, a.seed):
            d = a.dest / a.stage / row["name"]
            files = series.write(inputs, row, d)
            run_engine(a, row, d, files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=series.MODES)
    p.add_argument("stage", choices=series.CHUNKS)
    p.add_argument("--cores", nargs="+", type=int, required=True)
    p.add_argument("--grids", nargs="+", type=int, required=True, choices=series.GRIDS)
    p.add_argument("--seed", type=int)
    p.add_argument("--proof")
    execute(p.parse_args())
