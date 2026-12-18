"""Only MolPy launches and reads native LAMMPS rerun cases. No minimization or integration."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import molpy as mp
import torch

from bond_harmonics import export, inputs
from intra_scale import plan
from native_torsion import contract
from torsion_scan import common as c
from torsion_scan import deck


def run(source, dest, engine):
    meta = c.read(source / "case.json")
    c.require(
        c.digest(engine) == contract.SERIAL
        and meta["design"] == (plan.PREVIOUS if meta["fit"] else inputs.TEST)
        and meta["spec"] == inputs.SPEC
        and meta["head"] == export.FIT
        and meta["profile"] in export.head.MODES
        and meta["source"] == c.digest(export.__file__)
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


def scan(a):
    torch.set_num_threads(1)
    inputs.verify(a.root)
    c.require(c.digest(a.root / "records/fit.json") == export.FIT, "Unsealed readout")
    if a.dest.exists():
        raise FileExistsError(a.dest)
    for fit in (True, False):
        _, rows = inputs.bundle(a.previous, a.existing, a.staged, fit)
        part = "fit" if fit else "test"
        records = {}
        for name, row in rows.items():
            if a.pilot and name != a.pilot:
                continue
            for mode in export.head.MODES:
                key = name + "-" + mode
                folder = a.dest / part / key
                export.scan(row, folder / "input", a.root / "records/fit.json", mode)
                records[key] = run(folder / "input", folder / "engine", a.engine)
        c.require(len(records) == (2 if a.pilot else (8 if fit else 14)), "Incomplete cases")
        print(
            part,
            c.save(
                a.dest / part / "summary.json",
                dict(
                    fit=fit,
                    pilot=a.pilot,
                    driver=c.digest(__file__),
                    sources=inputs.sources(),
                    head=export.FIT,
                    records=records,
                ),
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "existing", "staged", "engine", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot")
    scan(p.parse_args())
