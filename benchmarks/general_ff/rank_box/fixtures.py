"""Build controls from the unchanged release 37 cell geometries."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from native_rank import frames, selection
from nonbonded.identity import digest, save
from polar_box import fixtures
from rank_box import export

MODES = ("r0-P", "r1-S", "r1-P", "r2-S", "r2-P")
DRY = ("water", "mix")
FINAL = (*DRY, "shifted", "reordered")


def sample(previous, label, mode, steps):
    cfg = fixtures.inputs(previous, label, steps)
    del cfg["mode"], cfg["solver"]
    return dict(
        cfg,
        permanent_rank=int(mode[1]),
        polarization=mode.endswith("P"),
        penetration=True,
        short_range="27A",
    )


def modules():
    return {
        m.__name__: digest(Path(m.__file__))
        for m in (export, selection, frames, export.cell, export.finite, fixtures, export.periodic)
    }


def build(a):
    torch.set_num_threads(1)
    if digest(a.root / "evidence/spec.md") != export.SPEC or not a.stage.isalnum():
        raise ValueError("Different experiment")
    path = a.root / "cases" / a.stage
    path.mkdir()
    cases = {}
    layout = DRY if a.pilot else FINAL
    for mode in MODES:
        for label in layout:
            name = label + "-" + mode
            req = sample(a.previous, label, mode, 0 if a.pilot or label not in DRY else 16)
            report = export.execute(a.weights, req, path / name, mesh=tuple(a.mesh))
            cases[name] = digest(path / name / "inference.json")
            print(
                name,
                report["graphs"],
                report["copies"],
                report["retained_r1_parameters"],
                flush=True,
            )
    print(
        save(
            path / "index.json",
            dict(
                spec=export.SPEC,
                modules=modules(),
                program=digest(Path(__file__)),
                cases=cases,
                pilot=a.pilot,
                mesh=a.mesh,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "previous", "weights"):
        p.add_argument(n, type=Path)
    p.add_argument("stage")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--mesh", nargs=2, type=int, default=list(export.MESH))
    build(p.parse_args())
