"""Native chains in LAMMPS. Static comparisons must clear the signed gate before any dynamics."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import run_with_molpy
from fixed_fit.contract import require
from native_torsion import contract, export, fixtures
from nonbonded.identity import digest, read, save


def run(a):
    this = Path(__file__)
    require(
        digest(a.root / "evidence/spec.md") == export.SPEC and digest(a.engine) == contract.SERIAL,
        "Unexpected executable or trial",
    )
    host = fixtures.host(a.host)
    verified = contract.verify(a.root, a.permit, this)["selected"] if a.permit else None
    cases = contract.plan(verified)
    if a.part:
        cases = [s for s in cases if s.split("-")[3] == a.part]
    require(bool(cases) and (not a.permit or not a.part), "Missing or partial MD profiles")
    torch.set_num_threads(1)
    program = contract.sources(this)
    a.dest.mkdir()
    out = {}
    for label in cases:
        req, quick = contract.sample(label)
        t = time.monotonic()
        src = a.dest / label / "input"
        engine = src.parent / "engine"
        h = export.execute(a.weights, req, src, quick=quick)
        d = read(src / "deck.json", h["deck"])
        require(
            d["steps"] == req["steps"]
            and d["dihedrals"] > 0
            and h["graphs"] == 2
            and h["copies"] == 4
            and h["graph_calls_per_step"] == d["network_calls_per_step"] == 0
            and d["mesh"] == ([36, 7] if quick else [64, 8]),
            "Unexpected program",
        )
        data = run_with_molpy.run(src, engine, str(a.engine))
        log = (engine / "log.lammps").read_text()
        require(
            data["frames"] == (9 if a.permit else 1)
            and "Dangerous builds = 0" in log
            and "Total wall time:" in log
            and "rigid/" not in log
            and "dihedral_style harmonic" in log
            and "E_dihed" in log
            and "fix advance all nve" in log
            and "WARNING:" not in log
            and "ERROR:" not in log,
            "Incorrect integration or missing completion",
        )
        outputs = {k: digest(engine / k) for k in ("log.lammps", "frames.dump", "summary.json")}
        out[label] = dict(
            input=digest(src / "inference.json"), frames=data["frames"], outputs=outputs
        )
        print(label, round(time.monotonic() - t, 2), h["graphs"], data["frames"], flush=True)
    require(program == contract.sources(this), "Changed sources")
    report = dict(
        spec=export.SPEC,
        program=program,
        cases=out,
        permit=a.permit,
        engine=digest(a.engine),
        gaff2=host,
    )
    print(save(a.dest / "native.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "host", "engine", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--permit")
    p.add_argument("--part", choices=("strict", "quick"))
    run(p.parse_args())
