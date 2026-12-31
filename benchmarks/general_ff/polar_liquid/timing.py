"""Select a mesh strictly among the predeclared numerically accepted grids."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from polar_liquid import validation

PRESSURE = "eebade2296a3f72e898f720b934fe9cb4ad9373fd10b737cb0a96a05fcfa1e7f"
TIMING = "6d96b199056ea43f599125bb0bf67f01c3d46038231acdacfb44520b38446953"


def header(root, stage, stamp):
    proof = read(root / "evidence/pressure.json", PRESSURE)
    if proof["program"] != digest(Path(validation.__file__)) or proof["inputs"] != validation.BASE:
        raise ValueError("Changed pressure verifier")
    h = validation.source(root, stage, stamp)
    if not h["grids"] or not set(map(int, h["grids"])) <= set(proof["approved"]):
        raise ValueError("Unverified mesh")
    return h, proof["approved"]


def benchmark(root, stage, stamp, timing):
    h, approved = header(root, stage, stamp)
    meshes = sorted(map(int, h["grids"]))
    if stage == "timing":
        if sorted(approved) != meshes or stamp != TIMING or h["steps"] < 32:
            raise ValueError("Benchmark all valid meshes")
    elif (
        not timing
        or stage != "smoke"
        or h["steps"] < 256
        or meshes != [read(root / "evidence/timing.json", timing)["chosen"]]
    ):
        raise ValueError("Use the fastest accepted mesh")
    items = {}
    with np.load(root / "records/geometry.npz") as coords:
        for mesh in meshes:
            m, records, _, _ = validation.read_trial(root, h, stamp, "137", mesh, coords)
            path = root / "trial" / stage / f"137-{mesh}" / "log.lammps"
            lines = path.read_text().splitlines()
            duration = {
                k: float(next(s.split(":")[1].split()[0] for s in lines if s.strip().startswith(k)))
                for k in ("Init    time:", "Mpole   time:", "Induce  time:", "Polar   time:")
            }
            passed = bool(
                0 < m["Tmin"] <= m["Tmax"] < 1500.0
                and m["Tend"] > 50.0
                and m["elapsed"] > 0.0
                and np.isfinite(records).all()
            )
            ms = m["elapsed"] * 1000 / h["steps"]
            items[str(mesh)] = dict(m, ms=ms, passed=passed, durations=duration)
            print(mesh, round(ms, 3), passed, m["Tend"], duration)
    selected = min(meshes, key=lambda n: (items[str(n)]["ms"], -n))
    if not all(v["passed"] for v in items.values()):
        raise ValueError("Inspect failing trajectory")
    record = dict(
        chosen=selected,
        stage=stage,
        trials=items,
        pressure=PRESSURE,
        source=stamp,
        parent=timing,
        steps=h["steps"],
        program=digest(Path(__file__)),
    )
    print(selected, save(root / "evidence" / (stage + ".json"), record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["timing", "smoke"])
    p.add_argument("stamp")
    p.add_argument("--timing")
    benchmark(**vars(p.parse_args()))
