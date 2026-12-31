"""Single-host benchmark using the verified MPICH LAMMPS executable."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

from native_water_mpi import LIB, LMP, MPI, MPX
from nonbonded.identity import digest, save
from rank_speed import series


def run(a, folder, trial, row):
    folder.mkdir()
    files = series.content(a.source, row, trial["config"])
    for name, data in files.items():
        (folder / name).write_bytes(data)
    hashes = {k: digest(folder / k) for k in files}
    prefix = a.mpx.parent.resolve().parent
    env = dict(
        PATH=f"{prefix}/bin:/usr/bin:/bin",
        HOME=str(folder.resolve()),
        LD_LIBRARY_PATH=f"{a.lmp.parent}:{prefix}/lib",
        OMP_NUM_THREADS="1",
    )
    cmd = [str(a.mpx), "-launcher", "fork", "-bind-to", "none"]
    for j in range(trial["ranks"]):
        if j:
            cmd.append(":")
        cmd.extend(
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
    start = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=folder, env=env, timeout=600, capture_output=True)
    except subprocess.TimeoutExpired as exc:
        return dict(passed=False, error=str(exc))
    duration = time.monotonic() - start
    (folder / "stdout").write_bytes(p.stdout)
    (folder / "stderr").write_bytes(p.stderr)
    log = folder / "log.lammps"
    dump = folder / "frames.dump"
    text = log.read_text() if log.is_file() else ""
    if (
        p.returncode
        or p.stdout.strip()
        or p.stderr.strip()
        or not dump.exists()
        or "WARNING:" in text
        or "ERROR:" in text
        or "Dangerous builds = 0" not in text
        or "Total wall time:" not in text
        or f"on {trial['ranks']} procs for 64 steps with 2187 atoms" not in text
        or any(digest(folder / k) != v for k, v in hashes.items())
    ):
        return dict(
            passed=False,
            error=f"exit={p.returncode} " + text[-740:] + p.stderr.decode(errors="replace")[-400:],
        )
    return dict(passed=True, inputs=hashes, elapsed=duration, log=digest(log), dump=digest(dump))


def execute(a):
    if (
        digest(a.root / "evidence/spec.md") != series.SPEC
        or digest(a.lmp) != LMP
        or digest(a.lmp.parent / "liblammps.so") != LIB
        or digest(a.mpx) != MPX
        or digest(a.mpx.parent.resolve().parent / "lib/libmpi.so.12") != MPI
        or not set(range(10, 14)) <= os.sched_getaffinity(0)
    ):
        raise ValueError("Different binary or CPU assignment")
    controls = series.roster(a.source, a.original)
    choice = series.selection(a.root, a.select, a.sha)
    phase = "pilot" if choice is None else "timing"
    code = digest(Path(series.__file__))
    runner = digest(Path(__file__))
    a.dest.mkdir()
    observations = {}
    for trial in series.runs(choice):
        name = trial["name"]
        folder = a.dest / name
        print("start", name, flush=True)
        result = run(a, folder, trial, controls[trial["source"]])
        observations[name] = dict(trial=trial, **result)
        save(folder / "record.json", observations[name])
        print("done", name, result.get("elapsed", result.get("error")), flush=True)
    if code != digest(Path(series.__file__)) or runner != digest(Path(__file__)):
        raise ValueError("Trial code changed during timing")
    print(
        save(
            a.dest / "index.json",
            dict(
                spec=series.SPEC,
                source=series.BASE,
                reference=series.RESULTS,
                phase=phase,
                series=code,
                driver=runner,
                software=[LMP, LIB, MPX, MPI],
                selection=a.select,
                approval=a.sha,
                records=observations,
            ),
        )
    )
    if not all(r["passed"] for r in observations.values()):
        raise ValueError("Engine exceptions recorded")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "original", "source", "dest", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("--select")
    p.add_argument("--sha")
    execute(p.parse_args())
