"""Read an existing LAMMPS three-site sweep and compare center forces to its own energies."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def check(folder):
    lines = (folder / "log.lammps").read_text().splitlines()
    (i,) = [k for k, line in enumerate(lines) if line.split()[:2] == ["Step", "PotEng"]]
    block = [v.split() for v in lines[i + 1 : i + 381]]
    if len(block) != 380 or any(int(v[0]) != k or len(v) != 7 for k, v in enumerate(block)):
        raise ValueError("Expected one 380-frame sweep")
    energy = [float(v[1]) for v in block]
    raw = (folder / "frames.dump").read_text().splitlines()
    if len(raw) != 380 * 12 or not all(map(math.isfinite, energy)):
        raise ValueError("Missing snapshot or invalid energy")
    xyz = []
    force = []
    for j in range(380):
        t = raw[12 * j : 12 * j + 12]
        if (
            t[0] != "ITEM: TIMESTEP"
            or int(t[1]) != j
            or t[3] != "3"
            or t[8] != "ITEM: ATOMS id x y z fx fy fz"
            or [int(v.split()[0]) for v in t[9:]] != [1, 2, 3]
        ):
            raise ValueError("Mismatched atom or step")
        a = [[float(x) for x in line.split()[1:]] for line in t[9:]]
        if any(len(r) != 6 or not all(map(math.isfinite, r)) for r in a):
            raise ValueError("Bad force or position")
        xyz.append([x for r in a for x in r[:3]])
        force.append([x for r in a for x in r[3:]])
    maxima = []
    for j in range(0, 380, 19):
        errors = []
        for k in range(9):
            hi, lo = j + 1 + k, j + 10 + k
            for idx in range(9):
                h = 1e-5 if k == idx else 0.0
                if (
                    max(abs(xyz[hi][idx] - xyz[j][idx] - h), abs(xyz[lo][idx] - xyz[j][idx] + h))
                    > 1e-12
                ):
                    raise ValueError("Wrong finite difference")
            errors.append(abs(force[j][k] + (energy[hi] - energy[lo]) / 2e-5))
        maxima.append(max(errors))
    return {
        "engine": lines[0],
        "frames": 380,
        "largest_error": max(maxima),
        "at_5A_180": maxima[-2],
        "at_5A_130": maxima[-1],
        "within_1e-5": max(maxima) < 1e-5,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path("."))
    result = check(p.parse_args().folder)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["within_1e-5"]:
        raise SystemExit(1)
