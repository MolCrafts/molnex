"""Time unchanged 74 LAMMPS cases with their original or faster numerical settings."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

import native_extended_box
from extended_solver import basis
from fixed_fit.contract import require
from nonbonded.identity import digest, save


def run(a):
    file = Path(__file__)
    require(
        digest(a.root / "evidence/spec.md") == basis.SPEC
        and digest(a.engine) == basis.audit.SERIAL,
        "Scope or serial engine",
    )
    torch.set_num_threads(1)
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) == 1 and os.getenv("OMP_NUM_THREADS") == "1", "Use taskset and one thread")
    targets = basis.permitted(a.root, a.permit, file) if a.permit else None
    order = basis.schedule(targets)
    inputs = basis.parents(a.source, bool(targets))
    programs = basis.program(file)
    a.dest.mkdir()
    results = []
    for i, (name, variant, rep) in enumerate(order):
        start = time.monotonic()
        root = a.dest / f"{i:03}-{name}-{variant}-{rep}"
        root.mkdir()
        expected = basis.stage(name, inputs[name], variant, root / "input")
        record = native_extended_box.launch(a.engine, root / "input", root / "engine")
        require(record["input"] == expected, "Changed input")
        results.append(dict(case=name, variant=variant, rep=rep, record=record))
        print(
            i, name, variant, rep, round(time.monotonic() - start, 3), record["elapsed"], flush=True
        )
    require(basis.program(file) == programs, "Source changed")
    report = dict(
        program=programs,
        cases=results,
        spec=basis.SPEC,
        permit=a.permit,
        engine=digest(a.engine),
        cpu=cpus[0],
    )
    print(save(a.dest / "native.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("root", "source", "dest", "engine"):
        p.add_argument(item, type=Path)
    p.add_argument("--permit")
    run(p.parse_args())
