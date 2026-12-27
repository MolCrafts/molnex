"""Compare stored output from the two native integrators at matching steps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import molpy
import numpy as np

LIMITS = dict(
    potential=0.02,
    kinetic=0.02,
    force=0.002,
    force_rms=0.0002,
    position=0.0002,
    velocity=0.00003,
)
N = 7800


def validate(a):
    if a.shape != (N, 13) or not np.isfinite(a).all() or abs(a[:, 3].sum()) > 1.0e-9:
        raise ValueError("Bad coordinates, identity or charges")
    np.testing.assert_array_equal(a[:, 0], np.arange(1, N + 1))


def errors(data, ref, mp, lmp):
    validate(data)
    validate(ref)
    np.testing.assert_array_equal(data[:, :4], ref[:, :4])
    delta = data[:, 4:] - ref[:, 4:]
    xyz = molpy.Box.cube(44.0).delta(ref[:, 4:7], data[:, 4:7], minimum_image=True)
    res = dict(
        potential=abs(mp[0] - lmp[0]),
        kinetic=abs(mp[1] - lmp[1]),
        position=np.max(abs(xyz)),
        velocity=np.max(abs(delta[:, 3:6])),
        force=np.max(abs(delta[:, 6:])),
        force_rms=np.sqrt(np.mean(delta[:, 6:] ** 2)),
    )
    return {k: float(v) for k, v in res.items()}


def compare(lmp, start, end, out):
    log = (lmp / "log.lammps").read_text()
    if (
        "WARNING:" in log
        or "ERROR:" in log
        or "Dangerous builds = 0" not in log
        or not log.startswith("LAMMPS (22 Jul 2025 - Update 4)")
    ):
        raise ValueError("Unclean or unverified reference")
    text = log.splitlines()
    th = next(
        i
        for i, line in enumerate(text)
        if line.split()[:4] == ["Step", "Temp", "PotEng", "KinEng"]
    )
    steps = json.loads((end / "summary.json").read_text())["steps"]
    if steps not in (1, 64):
        raise ValueError("Unregistered step count")
    values = np.loadtxt(text[th + 1 : th + steps + 2])
    np.testing.assert_array_equal(values[:, 0], np.arange(steps + 1))
    np.testing.assert_allclose(values[:, 2] + values[:, 3], values[:, 4], atol=2.0e-8, rtol=0)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite thermodynamic record")
    dump = (lmp / "states.dump").read_text().splitlines()
    if len(dump) != 2 * (N + 9):
        raise ValueError("Truncated reference")
    result = {}
    totals = []
    for i, (k, folder) in enumerate(((0, start), (steps, end))):
        record = json.loads((folder / "summary.json").read_text())
        if (
            record["steps"] != k
            or record["atoms"] != N
            or record["engine"] != "molpy.md.MD"
            or record["timestep_fs"] != 0.25
        ):
            raise ValueError("Trajectory metadata")
        lines = dump[(N + 9) * i : (N + 9) * (i + 1)]
        if (
            lines[:4] != ["ITEM: TIMESTEP", str(k), "ITEM: NUMBER OF ATOMS", str(N)]
            or lines[8] != "ITEM: ATOMS id mol type q x y z vx vy vz fx fy fz"
        ):
            raise ValueError("Unexpected LAMMPS output")
        np.testing.assert_array_equal(np.loadtxt(lines[5:8]), [[0.0, 44.0]] * 3)
        ref = np.loadtxt(lines[9:])
        data = np.load(folder / "state.npy", allow_pickle=False)
        mp = [record["potential"], record["kinetic"]]
        lmp_energies = values[k, 2:4].tolist()
        totals.append(np.array([sum(mp), sum(lmp_energies)]))
        res = errors(data, ref, mp, lmp_energies)
        result[k] = dict(molpy=mp, lammps=lmp_energies, error=res)
        if not i:
            identity = data[:, :4]
        else:
            np.testing.assert_array_equal(data[:, :4], identity)
    bad = [
        (k, j)
        for k, v in result.items()
        for j, x in v["error"].items()
        if not 0 <= x <= LIMITS[j]
    ]
    report = dict(
        passed=not bad,
        failed=bad,
        limits=LIMITS,
        steps=result,
        endpoint_delta_per_atom=dict(
            zip(("molpy", "lammps"), ((totals[1] - totals[0]) / N).tolist(), strict=True)
        ),
    )
    with out.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print({k: v["error"] for k, v in result.items()})
    if bad:
        raise ValueError(bad)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("lmp", "start", "end", "out"):
        p.add_argument(key, type=Path)
    compare(**vars(p.parse_args()))
