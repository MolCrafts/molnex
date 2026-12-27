"""Only MolPy launches and reads native LAMMPS rerun cases. No minimization or integration."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import molpy as mp
import torch

from native_torsion import contract
from torsion_scan import common as c
from torsion_scan import deck


def run(source, dest, engine):
    meta = c.read(source / "case.json")
    c.require(
        c.digest(engine) == contract.SERIAL
        and meta["geometry"] == deck.GEOMETRY
        and meta["network_calls_per_frame"] == 0
        and set(meta["files"]) == set(deck.SCAN_FILES)
        and all(c.digest(source / k) == v for k, v in meta["files"].items()),
        "Changed binary or inputs",
    )
    dest.mkdir(parents=True)
    opts = {
        "launcher": [],
        "timeout": 120,
        "env_vars": {"OMP_NUM_THREADS": "1"},
        "executable": str(engine),
    }
    driver = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": opts}}))
    paths = [source / "system.in", *[source / k for k in sorted(meta["files"]) if k != "system.in"]]
    start = time.monotonic()
    driver.run(paths, workdir=dest, capture_output=True)
    duration = time.monotonic() - start
    c.require(
        all(c.digest(dest / k) == v for k, v in meta["files"].items()), "Engine input mismatch"
    )
    text = (dest / "log.lammps").read_text()
    h = mp.io.read_lammps_log(dest / "log.lammps")
    c.require(
        text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
        and "WARNING:" not in text
        and "ERROR:" not in text
        and not h.warnings
        and "rerun poses.dump dump x y z box no" in text
        and "Total wall time:" in text,
        "Unverified native output",
    )
    stamp = c.save(
        dest / "status.json",
        dict(
            molpy=mp.__version__,
            engine=contract.SERIAL,
            driver=c.digest(__file__),
            case=c.digest(source / "case.json"),
            seconds=duration,
            outputs={k: c.digest(dest / k) for k in ("log.lammps", "frames.dump")},
        ),
    )
    print(dest.parent.name, meta["frames"], len(h.runs), duration, stamp, flush=True)
    return stamp


def build(a):
    torch.set_num_threads(1)
    h = c.design(a.root, deck.GEOMETRY)
    jobs = {}
    for name in a.names:
        for profile in a.profiles:
            folder = a.dest / (name + "-" + profile)
            deck.build(a.weights, folder, h["systems"], name, profile)
            jobs[folder.name] = run(folder / "input", folder / "engine", a.engine)
    print(
        c.save(
            a.dest / "summary.json",
            dict(
                design=deck.GEOMETRY,
                source=c.digest(deck.__file__),
                driver=c.digest(__file__),
                records=jobs,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "engine", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--names",
        nargs="+",
        choices=contract.fixtures.ORGANIC,
        default=list(contract.fixtures.ORGANIC),
    )
    p.add_argument("--profiles", nargs="+", choices=deck.PROFILES, default=deck.PROFILES)
    build(p.parse_args())
