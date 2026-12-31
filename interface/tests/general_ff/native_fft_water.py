"""Select the linked FFTW3 implementation explicitly and launch stock MPI LAMMPS."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from pathlib import Path

import native_rank_water as old
from fft_water import contract as c
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_water import audit, series


def env(binary, mpx, dest):
    prefix = mpx.parent.resolve().parent
    return dict(
        PATH=f"{prefix}/bin:/usr/bin:/bin",
        HOME=str(dest.resolve()),
        LD_LIBRARY_PATH=f"{binary.parent}:{prefix}/lib",
        OMP_NUM_THREADS="1",
    )


def linked(text, name):
    (library,) = re.findall(r"^\s*" + re.escape(name) + r" => (\S+) \(", text, re.M)
    return Path(library).resolve(strict=True)


def probe(binary, mpx, folder, library):
    prefix = mpx.parent.resolve().parent
    environment = env(binary, mpx, folder)

    def query(cmd):
        p = subprocess.run(
            cmd, capture_output=True, env=environment, cwd=folder, text=True, check=True
        )
        require(not p.stderr.strip(), "Unexpected runtime diagnostics")
        return p.stdout

    report = query([str(binary), "-h"])
    require(
        "22 Jul 2025 - Update 4" in report
        and "MPI v5.0: MPICH Version:      5.0.2" in report
        and "FFT precision  = double" in report
        and "FFT engine  = mpiFFT" in report
        and "FFT library = " + library + "\n" in report
        and all(k in report.split() for k in ("AMOEBA", "KSPACE", "RIGID", "MOLECULE")),
        "Unexpected LAMMPS engine, backend or packages",
    )
    lib = Path(prefix / "lib/libmpi.so.12").resolve(strict=True)
    fft = library == "FFTW3"
    so = binary if fft else binary.parent / "liblammps.so"
    text = query(["/usr/bin/ldd", str(so)])
    require(linked(text, "libmpi.so.12") == lib, "Changed MPI library")
    dependency = linked(text, "libfftw3.so.3") if fft else so
    native = [digest(p) for p in (binary, dependency, mpx, lib)]
    require(native[2:] == old.PINS[2:] and (fft or native == old.PINS), "Wrong installed build")
    return dict(
        library=library,
        native=native,
        dependency=dependency.name,
        mpi=lib.name,
        report=[
            l.strip()
            for l in report.splitlines()
            if l.startswith(("FFT ", "MPI v", "Large-scale "))
        ],
    )


def inspect(a):
    c.plan(a.root)
    where = a.root / "build"
    require(a.previous and digest(old.__file__) == c.OLD_DRIVER, "Different original driver")
    before = probe(a.previous, a.mpx, where, "KISS")
    after = probe(a.lmp, a.mpx, where, "FFTW3")
    files = {
        p: digest(where / p)
        for p in ("source.sha256", "Makefile.mnxmpi", "engine.txt", "linkage.txt")
    }
    path = a.root / "evidence/engine.json"
    require(not path.exists(), "Existing engine metadata")
    print(
        before,
        after,
        save(
            path,
            dict(
                builder=c.BUILD,
                plan=c.PLAN,
                source=digest(c.__file__),
                program=digest(__file__),
                previous=before,
                fftw=after,
                build=files,
            ),
        ),
    )


def verify(a):
    proof = c.build(a.root, a.engine)
    require(
        proof["program"] == digest(__file__)
        and proof["fftw"] == probe(a.lmp, a.mpx, a.root / "build", "FFTW3")
        and all(digest(a.root / "build" / k) == v for k, v in proof["build"].items())
        and len(a.cores) in series.COUNTS
        and len(set(a.cores)) == len(a.cores)
        and set(a.cores) <= os.sched_getaffinity(0),
        "Unverified native runtime",
    )
    return proof["fftw"]["native"]


def launch(a, case, folder, files, pins):
    require(
        case["ranks"] == len(a.cores)
        and not (folder / "status.json").exists()
        and sorted(x.name for x in folder.iterdir()) == sorted(files)
        and all(digest(folder / k) == h for k, h in files.items()),
        "Bad fresh native input",
    )
    cmd = [str(a.mpx), "-launcher", "fork", "-bind-to", "none"]
    for j, core in enumerate(a.cores):
        if j:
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
    print(case["name"], "start", flush=True)
    start = time.monotonic()
    p = subprocess.run(cmd, cwd=folder, env=env(a.lmp, a.mpx, folder), capture_output=True)
    elapsed = time.monotonic() - start
    (folder / "stdout").write_bytes(p.stdout)
    (folder / "stderr").write_bytes(p.stderr)
    outputs = ["log.lammps", "oxygen.dump", "frames.dump"]
    if case["stage"] == "production":
        outputs += ["restart.a", "restart.b"]
    log = folder / "log.lammps"
    text = log.read_text() if log.exists() else ""
    matches = re.findall(r"Loop time of (\S+) on (\d+) procs for (\d+) steps with 2187 atoms", text)
    valid = (
        not p.returncode
        and not p.stderr.strip()
        and not p.stdout.strip()
        and text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
        and "ERROR:" not in text
        and "WARNING:" not in text
        and "Dangerous builds = 0" in text
        and len(matches) == 1
        and tuple(map(int, matches[0][1:])) == (case["ranks"], case["steps"])
        and text.splitlines()[-1].startswith("Total wall time:")
        and all((folder / k).is_file() and (folder / k).stat().st_size > 0 for k in outputs)
        and all(digest(folder / k) == h for k, h in files.items())
    )
    record = dict(
        pass_native=bool(valid),
        trial=case,
        cores=a.cores,
        seconds=elapsed,
        exit=p.returncode,
        native=pins,
        inputs=files,
        source=series.BASE,
        plan=c.PARENT,
        program=digest(__file__),
        variants=digest(series.__file__),
        approval=a.proof,
        engine=a.engine,
        replay=c.PLAN,
        outputs={k: digest(folder / k) for k in outputs if (folder / k).is_file()},
    )
    stamp = save(folder / "status.json", record)
    if not valid:
        raise ValueError((case["name"], p.returncode, text[-500:], p.stderr[-500:]))
    print(case["name"], round(elapsed, 3), stamp, flush=True)


def run(a):
    pins = verify(a)
    n = len(a.cores)
    inputs = series.reference(a.root, a.source, a.mode)
    if a.stage == "production":
        h = c.approved(a.root, a.engine, a.mode, a.proof)
        require(a.grids == [h["grid"]] and n == h["ranks"], "Different production configuration")
    else:
        require(not a.proof, "No production permit during preflight")
    for grid in a.grids:
        for case in series.plan(a.mode, a.stage, grid, n, a.seed):
            dest = a.dest / a.stage / case["name"]
            if (dest / "status.json").exists():
                meta = read(dest / "status.json")
                require(
                    meta["cores"] == a.cores and meta["engine"] == a.engine, "Unverified repetition"
                )
                audit.trial(inputs, a.dest, case, digest(__file__), pins, a.proof)
                continue
            launch(a, case, dest, series.write(inputs, case, dest), pins)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=(*series.CHUNKS, "inspect"))
    p.add_argument("--previous", type=Path)
    p.add_argument("--mode", choices=series.MODES)
    p.add_argument("--cores", type=int, nargs="+")
    p.add_argument("--grids", type=int, nargs="+", choices=series.GRIDS)
    p.add_argument("--seed", type=int)
    p.add_argument("--engine")
    p.add_argument("--proof")
    a = p.parse_args()
    if a.stage == "inspect":
        inspect(a)
    else:
        run(a)
