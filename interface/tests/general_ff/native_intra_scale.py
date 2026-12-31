"""Only MolPy launches and reads native LAMMPS rerun cases. No minimization or integration."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import molpy as mp
import torch

from intra_scale import plan, variant
from native_torsion import contract
from torsion_scan import common as c
from torsion_scan import deck


def run(source, dest, engine):
    meta = c.read(source / "case.json")
    c.require(
        c.digest(engine) == contract.SERIAL
        and meta["design"] == (plan.PREVIOUS if meta["fit"] else variant.TEST)
        and meta["spec"] == plan.SPEC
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
    c.require(c.digest(a.root / "evidence/spec.md") == plan.SPEC, "Mismatching plan")
    fit = a.selection is None
    if fit:
        systems, _ = plan.load_dev(a.previous)
        branches = dict(base=plan.BASE, zero=0.0, one=1.0)
    else:
        h = c.read(a.root / "records/fit.json", a.selection)
        c.require(h["design"] == variant.TEST and h["spec"] == plan.SPEC, "Fit provenance")
        systems = plan.test_data(a.root, variant.TEST)
        branches = dict(base=plan.BASE, half=0.5, fit=h["s"], P0=plan.BASE)
    jobs = {}
    names = plan.NAMES[:4] if fit else plan.NAMES
    for name in names:
        if a.pilot and name != a.pilot:
            continue
        templates = {}
        for branch, s in branches.items():
            profile = "P0" if branch == "P0" else "P2"
            if profile not in templates:
                templates[profile] = variant.parent(
                    systems, a.dest, a.weights, name, profile, fit, a.archive
                )
            folder = a.dest / (name + "-" + branch)
            variant.create(templates[profile], folder, branch, s, fit)
            jobs[folder.name] = run(folder / "input", folder / "engine", a.engine)
    print(
        c.save(
            a.dest / "summary.json",
            dict(
                design=plan.PREVIOUS if fit else variant.TEST,
                spec=plan.SPEC,
                fit=fit,
                selection=a.selection,
                source=c.digest(variant.__file__),
                driver=c.digest(__file__),
                records=jobs,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "previous", "archive", "weights", "engine", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--selection")
    p.add_argument("--pilot", choices=plan.NAMES)
    build(p.parse_args())
