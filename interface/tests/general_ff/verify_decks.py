"""Replay the delivered examples in clean directories with engine inputs only.

Invocation with MolPy and the benchmark on the Python path
python interface/tests/general_ff/verify_decks.py examples /path/to/lmp report.json
Only run the verified example inputs. The engine executes the supplied scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from native_tables import frames


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def series(log, column):
    data = {}
    pos = None
    for line in log.splitlines():
        row = line.split()
        if not row:
            continue
        if row[0] == "Step" and column in row:
            pos = row.index(column)
        elif pos is not None:
            if not row[0].isdecimal():
                pos = None
                continue
            data[int(row[0])] = float(row[pos])
    if (
        not data
        or min(data) != 0
        or max(data) + 1 != len(data)
        or not all(map(math.isfinite, data.values()))
    ):
        raise ValueError("Missing or nonfinite thermo samples")
    return list(data.values())


def verify_trajectory(path, atoms, n_frames, charges=None):
    maximum = 0.0
    with mp.io.lammps.LammpsDumpReader(path) as dump:
        for step, f in zip(range(n_frames), dump, strict=True):
            fields = tuple(f["atoms"].keys())
            if fields[:1] != ("id",) or (charges and fields[:2] != ("id", "charge")):
                raise ValueError("Expected atom IDs and registered charges")
            rows = frames.dump_rows(f, fields, atoms, step=step)
            if charges:
                expected = np.array([charges[i] for i in range(1, atoms + 1)])
                maximum = max(maximum, float(np.abs(rows[:, 1] - expected).max()))
    if maximum > 1e-12:
        raise ValueError("Charge changed during dynamics")
    return maximum


def verify_manifest(folder):
    if not (folder / "manifest.json").exists():
        return
    record = read(folder / "manifest.json")
    for name, checksum in record["files"].items():
        if Path(name).name != name or digest(folder / name) != checksum:
            raise ValueError(f"Changed file {folder / name}")


def run_one(root, rel, lmp, libs):
    src = (root / rel).parent
    verify_manifest(src)
    family = rel.parts[1]
    mode = src.name
    inputs = [rel.name, "system.data"]
    for name in ("system.in.init", "system.in.settings", "charges.in"):
        if "include " + name in (root / rel).read_text():
            inputs.append(name)
    observation = {"inputs": inputs}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in inputs:
            shutil.copyfile(src / name, work / name)
        env = dict(HOME=tmp, PATH="/usr/bin:/bin", OMP_NUM_THREADS="1")
        if libs:
            env["LD_LIBRARY_PATH"] = libs
        args = [lmp, "-in", rel.name, "-screen", "none"]
        if family == "periodic":
            args.extend(["-var", "accuracy", "1e-10"])
        proc = subprocess.run(
            args, env=env, cwd=work, timeout=240, capture_output=True, text=True
        )
        log = (work / "log.lammps").read_text() if (work / "log.lammps").exists() else ""
        if proc.returncode or "ERROR:" in log:
            raise ValueError(f"{rel}: {log[-550:]} {proc.stderr[-250:]}")
        observation["version"] = log.splitlines()[0]
        if family in ("periodic", "component"):
            expected = read(src.parent / "checks.json")[mode]
            value = float((work / "energy").read_text())
            if family == "periodic":
                ref = expected["reference"]
                tol = 1e-4
            else:
                ref = expected["data"]["energy"]
                tol = 1e-8
            if not abs(value - ref) <= tol:
                raise ValueError((rel, value, ref))
            observation.update(energy=value, error=abs(value - ref))
        elif rel.parts[0] == "nve":
            expected = read(root / "nve/checks.json")["results"][mode][family]
            total = series(log, "TotEng")
            drift = max(abs(v - total[0]) for v in total)
            if (
                len(total) != expected["steps"] + 1
                or abs(drift - expected["max_abs_drift"]) > 1e-6
                or drift > 0.05
            ):
                raise ValueError((rel, drift))
            atoms = frames.numbered(work / "system.data", 39)["atoms"]
            charges = dict(zip(atoms["id"].tolist(), atoms["charge"].tolist(), strict=True))
            change = verify_trajectory(work / "trajectory.dump", 39, len(total), charges)
            observation.update(frames=len(total), max_drift=drift, max_charge_change=change)
        else:
            energy = series(log, "PotEng")
            if len(energy) != 6:
                raise ValueError("Wrong integration length")
            count = {"mixture": 39, "scale": 7800, "opls": 32}[family]
            verify_trajectory(work / "trajectory.dump", count, 6)
            key = mode.removesuffix("-include")
            key = {"package": "project_body", "sliced": "direct"}.get(key, key)
            if family == "scale":
                expected = read(src.parent.parent / "mixture/checks.json")[key]["initial"] * 200
            else:
                expected = read(src.parent / "checks.json")[key]["initial"]
            if abs(energy[0] - expected) > 1e-7:
                raise ValueError((rel, energy[0], expected))
            observation.update(
                frames=len(energy),
                initial=energy[0],
                final=energy[-1],
                dump=digest(work / "trajectory.dump"),
            )
    return observation


def verify(root, lmp, libs=None, *, candidate="b6"):
    if candidate not in ("b6", "b5all"):
        raise ValueError("Unknown comparison model")
    files = sorted(itertools.chain(root.rglob("system.in"), root.rglob("in.static")))
    if len(files) != 52:
        raise ValueError(f"Expected 52 native test cases, got {len(files)}")
    data = {}
    for path in files:
        rel = path.relative_to(root)
        data[str(rel.parent)] = run_one(root, rel, lmp, libs)
        print(len(data), rel, flush=True)
    for arm in ("b5x", candidate):

        def same(family, first, second, prefix=arm):
            if (
                data[f"{prefix}/{family}/{first}"]["dump"]
                != data[f"{prefix}/{family}/{second}"]["dump"]
            ):
                raise ValueError((prefix, family, first, second))

        same("opls", "original", "identity")
        same("mixture", "original", "identity-include")
        same("mixture", "project_body", "package")
        for mode in ("direct", "project", "project_body"):
            same("mixture", mode, mode + "-include")
    for arm in ("original", "b5x", candidate):
        if data["nve/fine/" + arm]["max_drift"] > 0.5 * data["nve/coarse/" + arm]["max_drift"]:
            raise ValueError(f"Time-step convergence failed for {arm}")
    return dict(engine_sha256=digest(lmp), cases=len(data), records=data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "lmp", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--library-path")
    p.add_argument("--candidate", choices=("b6", "b5all"), default="b6")
    args = p.parse_args()
    result = verify(
        args.root.absolute(), args.lmp.absolute(), args.library_path, candidate=args.candidate
    )
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["cases"], "native inputs verified")
