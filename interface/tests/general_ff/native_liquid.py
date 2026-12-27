"""Run the paired, single-thread 34 diagnostics with the verified native binary."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from liquid_check import system
from native_rigid_cost import BINARY, LIBRARY
from native_switches import run_engine
from nonbonded.identity import digest, read, save

DECKS = "68e76e0096a034b06db90c5d7a77fb3d6a3cecda6eed40872ba82cbff6f37a0b"


def full(work, engine, lib):
    env = dict(HOME=str(work), OMP_NUM_THREADS="1", PATH="/usr/bin:/bin", LD_LIBRARY_PATH=lib)
    result = subprocess.run(
        [engine, "-in", "system.in", "-screen", "none"],
        env=env,
        cwd=work,
        timeout=43200,
        text=True,
        capture_output=True,
    )
    log = (work / "log.lammps").read_text()
    if (
        result.returncode
        or "WARNING:" in log
        or "ERROR:" in log
        or not log.startswith("LAMMPS (22 Jul 2025 - Update 4)")
    ):
        raise ValueError((work, (log + result.stderr)[-1200:]))
    return log


def run(a):
    pilot = a.mode == "trial"
    h = system.reference(a.root, DECKS)
    if digest(a.lmp) != BINARY or digest(a.lmp.parent / "liblammps.so") != LIBRARY:
        raise ValueError("Binary or library mismatch")
    if not pilot:
        from liquid_check import audit

        data = read(a.root / "evidence/check.json", a.check)
        record = read(a.root / "records/trial.json", data["results"])
        if (
            not a.check
            or not data["passed"]
            or data["code"] != digest(Path(audit.__file__))
            or record["code"] != digest(Path(__file__))
            or record["decks"] != DECKS
            or record["binary"] != BINARY
            or record["library"] != LIBRARY
        ):
            raise ValueError("Missing or inconsistent preflight")
    root = a.root / a.mode

    def one(key):
        case = h["cases"][key]
        work = root / key
        work.mkdir()
        src = a.root / "decks" / key
        start = time.monotonic()
        print("begin", key, os.getpid(), time.time(), flush=True)
        if pilot:
            log = run_engine(src, work, list(case["files"]), a.lmp, a.lib)
        else:
            for k, stamp in case["files"].items():
                shutil.copyfile(src / k, work / k)
                if digest(work / k) != stamp:
                    raise ValueError("Changed deck in work directory")
            log = full(work, a.lmp, a.lib)
        if not log.splitlines()[-1].startswith("Total wall time:") or any(
            s not in log
            for s in (
                "G vector (1/distance) = 0.36",
                "grid = 36 36 36",
                "stencil order = 7",
                "master list distance cutoff = 13.2",
                f"for {case['steps']} steps with 2187 atoms",
            )
        ):
            raise ValueError(("Incomplete or unmatched run", key))
        elapsed = time.monotonic() - start
        out = dict(
            seconds=elapsed,
            files={k: digest(work / k) for k in ("log.lammps", "oxygen.dump", "frames.dump")},
        )
        save(work / "completed.json", out)
        print("complete", key, elapsed, flush=True)
        return out

    keys = [m + "-" + tag for tag, *_ in system.settings(pilot) for m in system.MODELS]
    if any((root / k).exists() for k in keys):
        raise FileExistsError("Prior work present")
    with ThreadPoolExecutor(max_workers=2 if pilot else 6) as pool:
        results = dict(zip(keys, pool.map(one, keys), strict=True))
    record = dict(
        decks=DECKS,
        code=digest(Path(__file__)),
        binary=BINARY,
        library=LIBRARY,
        check=a.check,
        details=results,
    )
    print(save(a.root / "records" / (a.mode + ".json"), record), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lmp", type=Path)
    p.add_argument("lib")
    p.add_argument("mode", choices=("trial", "simulation"))
    p.add_argument("--check")
    run(p.parse_args())
