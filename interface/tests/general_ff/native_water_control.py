"""Run the three matched rigid-water controls via LAMMPS with the 34 execution path."""

from __future__ import annotations

import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import native_liquid as native
from liquid_check import audit, system
from nonbonded.identity import digest, read, save
from water_control import control

DECKS = "2019bc9f0a2bce8dda1dfd6827c2afc20687c31d18a52b14adf34195cad757cc"
RUNNER = "83fd9e46fcabec98da4868d9c2f05a6051dedff0054a6836936667f991fd0526"


def trial_checks(root, record, h, stamp):
    results = {}
    checks = {}
    with np.load(root / "records/start.npz", allow_pickle=False) as start:
        for name in control.MODELS:
            cases = {}
            for tag, *_ in system.settings(True):
                k = name + "-" + tag
                cases[tag] = audit.verify(
                    root, "trial", k, h["cases"][k], record["details"][k], start
                )
                results[k] = cases[tag][0]
            checks[name] = audit.pressure(cases)
            print(name, checks[name], results[name + "-pilot"])
    passed = all(v["passed"] for v in checks.values())
    print(
        save(
            root / "evidence/check.json",
            dict(checks=checks, metrics=results, passed=passed, trial=stamp),
        )
    )
    if not passed:
        raise ValueError("Pressure mismatch")


def run(a):
    pilot = a.mode == "trial"
    h = control.reference(a.root, DECKS)
    if (
        digest(a.lmp) != native.BINARY
        or digest(a.lmp.parent / "liblammps.so") != native.LIBRARY
        or digest(Path(native.__file__)) != RUNNER
    ):
        raise ValueError("Changed engine")
    signature = dict(
        decks=DECKS,
        code=digest(Path(__file__)),
        binary=native.BINARY,
        library=native.LIBRARY,
        runner=RUNNER,
    )
    if not pilot:
        if not a.check:
            raise ValueError("Missing preflight")
        cert = read(a.root / "evidence/check.json", a.check)
        record = read(a.root / "records/trial.json", cert["trial"])
        if not cert["passed"] or any(record[k] != v for k, v in signature.items()):
            raise ValueError("Inconsistent trial")
    keys = [name + "-" + tag for tag, *_ in system.settings(pilot) for name in control.MODELS]
    if any((a.root / a.mode / k).exists() for k in keys):
        raise FileExistsError("Output exists")

    def one(k):
        src = a.root / "decks" / k
        work = a.root / a.mode / k
        c = h["cases"][k]
        work.mkdir()
        print("begin", k, flush=True)
        start = time.monotonic()
        if pilot:
            log = native.run_engine(src, work, list(c["files"]), a.lmp, a.lib)
        else:
            for path, expected in c["files"].items():
                shutil.copyfile(src / path, work / path)
                if digest(work / path) != expected:
                    raise ValueError("Mismatched input")
            log = native.full(work, a.lmp, a.lib)
        if not log.splitlines()[-1].startswith("Total wall time:") or any(
            t not in log
            for t in (
                "G vector (1/distance) = 0.36",
                "grid = 36 36 36",
                "stencil order = 7",
                "master list distance cutoff = 13.2",
                f"for {c['steps']} steps with 2187 atoms",
            )
        ):
            raise ValueError(("Incomplete", k))
        data = dict(
            seconds=time.monotonic() - start,
            files={f: digest(work / f) for f in ("log.lammps", "oxygen.dump", "frames.dump")},
        )
        save(work / "completed.json", data)
        print("complete", k, data["seconds"], flush=True)
        return data

    with ThreadPoolExecutor(max_workers=3 if pilot else 9) as pool:
        results = dict(zip(keys, pool.map(one, keys), strict=True))
    payload = dict(**signature, check=a.check, details=results)
    stamp = save(a.root / "records" / (a.mode + ".json"), payload)
    print(stamp, flush=True)
    if pilot:
        trial_checks(a.root, payload, h, stamp)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lmp", type=Path)
    p.add_argument("lib")
    p.add_argument("mode", choices=("trial", "simulation"))
    p.add_argument("--check")
    run(p.parse_args())
