"""Validate a held fixed native periodic example with MolPy and LAMMPS."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import torch

import run_with_molpy as native
from bond_harmonics import attach, export, inputs
from native_torsion import contract
from torsion_scan import common as c

PARENT = "d56daad2579de091744a65f811ad7667dad053cf06314c4cc82aa3149a175c0b"
PREDICTIONS = "78d9358998ed641beb25f1c7b3b9ab99291348bc80f547baf682c7784c3e6138"


def execute(src, work, binary):
    # A 64^3, order-eight induced PME trajectory may exceed the short example
    # timeout on a busy host. Keep the same one-process engine and input files.
    deck = native.inputs(src)
    kwargs = dict(
        launcher=[], timeout=900, env_vars={"OMP_NUM_THREADS": "1"}, executable=str(binary)
    )
    engine = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": kwargs}}))
    files = [src / "system.in", *(src / k for k in sorted(deck["files"]) if k != "system.in")]
    work.mkdir(parents=True)
    engine.run(files, workdir=work, capture_output=True)
    c.require(
        all(c.digest(work / k) == v for k, v in deck["files"].items()), "Changed native input"
    )
    _, thermo = native.thermo(work / "log.lammps")
    native.trajectory(work / "frames.dump", thermo["Step"])
    return dict(steps=int(thermo["Step"][-1]), frames=len(thermo))


def run(a):
    torch.set_num_threads(1)
    inputs.verify(a.root)
    pred = c.read(a.root / "evidence/predictions.json", PREDICTIONS)
    c.require(
        pred["head"] == export.FIT
        and pred["export"] == c.digest(export.__file__)
        and c.digest(a.engine) == contract.SERIAL,
        "Changed exporter or engine",
    )
    samples = c.read(a.checked / "audit.json", PARENT)["samples"]
    results = {}
    for variant in ("full", "quick"):
        name = "ethanol-P2-256"
        src = a.checked / name / variant
        files = samples[name]["runs"][variant]["files"]
        c.require({x.name: c.digest(x) for x in src.iterdir()} == files, "Changed periodic example")
        base = a.work / variant
        h = attach.write(src, base / "input", a.root / "records/fit.json")
        result = execute(base / "input", base / "engine", a.engine)
        c.require(result["steps"] == 256 and result["frames"] == 9, "Incomplete periodic MD")
        results[variant] = dict(
            input=h,
            steps=result["steps"],
            frames=result["frames"],
            engine=c.digest(a.engine),
            outputs={k: c.digest(base / "engine" / k) for k in ("frames.dump", "log.lammps")},
        )
        print(variant, results[variant], flush=True)
    print(
        c.save(
            a.work / "status.json",
            dict(
                source=PARENT,
                attach=c.digest(attach.__file__),
                predictions=PREDICTIONS,
                driver=c.digest(__file__),
                cases=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "checked", "work", "engine"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
