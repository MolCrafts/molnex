"""Send precomputed periodic input files to unmodified LAMMPS through MolPy."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import run_with_molpy
from extended_box import export, fixtures
from native_shef import SERIAL
from nonbonded.identity import digest, read, save
from rank_box import reader


def launch(engine, src, out):
    if digest(engine) != SERIAL:
        raise ValueError("Different native executable")
    report = read(src / "inference.json")
    deck = read(src / "deck.json", report["deck"])
    req = read(src / "request.json", report["request"])
    params = read(src / "parameters.json", deck["parameters"])
    if (
        report["extension"] != export.SPEC
        or deck["extension"] != export.SPEC
        or params["extension"] != export.SPEC
        or report["interaction"] != params["interaction"]
        or deck["network_calls_per_step"]
        or report["graph_calls_per_step"]
        or deck["steps"] != req["steps"]
        or deck["molecules"] != report["copies"]
        or report["graphs"] != len(req["templates"])
        or set(deck["files"]) != set(export.box.cell.FILES)
    ):
        raise ValueError("Unverified offline deck")
    run_with_molpy.run(src, out, str(engine))
    x, f, thermo, elapsed = reader.frames(out, deck, params)
    log = (out / "log.lammps").read_text()
    lines = [r for r in log.splitlines() if r.startswith("Rigid interaction kcal/mol ")]
    last = thermo[-1, 1] - params["interaction"]["reference_pe"]
    if (
        len(lines) != 1
        or not abs(float(lines[0].split()[-1]) - last) < 1e-9
        or "Dangerous builds = 0" not in log
        or "Total wall time:" not in log
        or (
            req["steps"]
            and f"{deck['molecules']} rigid bodies with {deck['atoms']} atoms" not in log
        )
        or not np.isfinite(f).all()
    ):
        raise ValueError("Invalid completion or shifted energy")
    return dict(
        input=digest(src / "inference.json"),
        frames=len(x),
        elapsed=elapsed,
        interaction=float(last),
        outputs={k: digest(out / k) for k in ("frames.dump", "log.lammps", "summary.json")},
    )


def run(a):
    torch.set_num_threads(1)
    if digest(a.root / "evidence/spec.md") != export.SPEC:
        raise ValueError("Different protocol")
    if a.steps:
        if not a.permit:
            raise ValueError("Require successful static validation before MD")
        proof = read(a.root / "evidence/permitted.json", a.permit)
        if (
            proof["spec"] != export.SPEC
            or proof["driver"] != digest(Path(__file__))
            or proof["fixtures"] != digest(Path(fixtures.__file__))
            or proof["export"] != digest(Path(export.__file__))
            or not proof["passed"]
            or any(k + "-" + m not in proof["cases"] for k in a.names for m in a.modes)
        ):
            raise ValueError("Unverified profiles")
    a.dest.mkdir()
    cases = {}
    failed = {}
    for name in a.names:
        for mode in a.modes:
            for transform in a.changes:
                trial = name + "-" + mode + "-" + transform
                folder = a.dest / trial
                folder.mkdir()
                start = time.monotonic()
                try:
                    req = fixtures.sample(name, mode, steps=a.steps, transform=transform)
                    info = export.execute(a.weights, req, folder / "input")
                    r = launch(a.engine, folder / "input", folder / "engine")
                    cases[trial] = r
                    print(
                        trial,
                        round(time.monotonic() - start, 3),
                        r["interaction"],
                        info["interaction"]["reference_pe"],
                        flush=True,
                    )
                except (RuntimeError, ValueError, AssertionError) as e:
                    failed[trial] = repr(e)[-900:]
                    print(trial, "failed", failed[trial], flush=True)
    record = dict(
        cases=cases,
        failed=failed,
        spec=export.SPEC,
        driver=digest(Path(__file__)),
        fixtures=digest(Path(fixtures.__file__)),
        export=digest(Path(export.__file__)),
        engine=digest(a.engine),
        wrapper=digest(Path(run_with_molpy.__file__)),
        permit=a.permit,
        steps=a.steps,
    )
    print(save(a.dest / "native.json", record))
    if failed:
        raise ValueError("Incomplete native validation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "dest", "engine"):
        p.add_argument(k, type=Path)
    p.add_argument("--names", nargs="+", choices=fixtures.BASE, default=fixtures.PILOT)
    p.add_argument("--modes", nargs="+", choices=fixtures.SETTINGS, default=["P2"])
    p.add_argument(
        "--changes", nargs="+", choices=("initial", "translate", "reorder"), default=["initial"]
    )
    p.add_argument("--steps", type=int, choices=(0, 128), default=0)
    p.add_argument("--permit")
    run(p.parse_args())
