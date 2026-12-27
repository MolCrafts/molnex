"""Audit numerical sensitivity and rigid-body thermodynamics from the engine's own output."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import audit
from liquid_check import system as s
from nonbonded.identity import digest, read, save
from polar_liquid import cells

BASE = "0199a63cebb390edd48e9d4335bb062e56ef63a3d8aba2362c2993d411daa5c8"
GEOMETRY = "9cd792c65b41d8efbbc1a744d3a733e2dfdfee171ef67a6505c3cf46ef91fc17"
COLUMNS = (
    "Step Temp KinEng PotEng TotEng Press Volume c_pbare c_parts[4] "
    "c_parts[5] E_vdwl E_coul E_long E_mol v_pcom c_sumterm[1] c_sumterm[2]"
).split()


def thermo(path, mesh, steps, box):
    file = path / "log.lammps"
    text = file.read_text()
    expected = f"bsorder {cells.MESH[mesh]} FFT {mesh} {mesh} {mesh}"
    required = (
        "polar: cut 12 aewald 0.37 " + expected,
        "multipole: cut 12 aewald 0.36 " + expected,
        f"AMOEBA group count: {s.N}",
        "Loop time of ",
    )
    if (
        any(x not in text for x in required)
        or text.count("pair table, perpetual, skip from (1)") != 2
        or "Dangerous builds = 0" not in text
        or "WARNING:" in text
        or "ERROR:" in text
    ):
        raise ValueError((path, "Unknown grid, charge groups or neighbor rebuilds"))
    log = mp.io.read_lammps_log(file)
    (run,) = log.runs
    if (
        log.version != "LAMMPS (22 Jul 2025 - Update 4)"
        or log.warnings
        or run.thermo.columns != COLUMNS
    ):
        raise ValueError("Invalid solver or thermo terms")
    a = run.thermo.rows
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite output")
    audit.close(a[:, 0], np.unique(np.r_[np.arange(0, steps + 1, 64), steps]), 0.0)
    audit.close(a[:, 6], box**3)
    audit.close(a[:, 3], a[:, 10:13].sum(1))
    audit.close(a[:, 11], a[:, 8:10].sum(1))
    audit.close(a[:, 12:14], 0.0)
    audit.close(a[:, 4], a[:, 2] + a[:, 3])
    audit.close(a[:, 2], a[:, 1] * (s.DOF * s.KB / 2))
    audit.close(a[:, 14], a[:, 7] + (a[:, 15] * s.MVV2E - a[:, 16]) * s.NKTV2P / (3 * a[:, 6]))
    elapsed = float(text.split("Loop time of ")[1].split()[0])
    return a, elapsed


def read_trial(root, h, stamp, key, mesh, coords):
    c = h["cases"][key]
    stage = h["stage"]
    path = root / "trial" / stage / f"{key}-{mesh}"
    status = read(path / "status.json")
    expected = c["files"] | {"system.key": h["grids"][str(mesh)]}
    if (
        status["case"] != key
        or status["index"] != stamp
        or status["inputs"] != expected
        or status["mesh"] != mesh
        or status["engine"] != cells.BINARY
        or set(expected) != set(cells.export.FILES)
        or not {"log.lammps", "frames.dump", "oxygen.dump"} <= set(status["outputs"])
        or any(digest(path / k) != v for k, v in (expected | status["outputs"]).items())
    ):
        raise ValueError("Unauthenticated LAMMPS output")
    steps = h["steps"]
    box = s.BOX * c["scale"]
    base = coords[c["base"]]
    init = base + s.center(base) * (c["scale"] - 1)
    t, elapsed = thermo(path, mesh, steps, box)
    ti = {int(r[0]): r for r in t}
    audit.close(t[0, 1], s.T if c["seed"] else 0.0, 1.0e-9)
    oxy = dict(audit.trajectory(path / "oxygen.dump", box, steps, True))
    checks = []
    for i, u in audit.trajectory(path / "frames.dump", box, steps, False):
        if i == 0:
            initial = u.copy()
            audit.close(initial[:, :, 4:7], init, 1e-10)
            audit.close(initial[:, :, 7:10], coords[str(c["seed"])] if c["seed"] else 0.0, 1e-9)
        audit.close(oxy[i], u[:, 0, 4:7], 1.0e-11)
        checks.append(audit.frame(u, init, ti[i], h["q"]))
    maxima = {k: max(r[k] for r in checks) for k in checks[0]}
    maxima.update(
        samples=len(t),
        snapshots=len(checks),
        oxygen=len(oxy),
        elapsed=elapsed,
        status=digest(path / "status.json"),
        Tend=float(t[-1, 1]),
        Tmax=float(t[:, 1].max()),
        Tmin=float(t[:, 1].min()),
    )
    return maxima, t, initial, np.stack(list(oxy.values()))


def pressure(lo, mid, hi):
    delta = -(hi[3] - lo[3]) * s.NKTV2P / (hi[6] - lo[6])
    value = mid[14]
    change = abs(value - delta)
    bound = max(10.0, 0.005 * abs(delta))
    return dict(
        fd=float(delta),
        com=float(value),
        error=float(change),
        bound=float(bound),
        passed=bool(change <= bound),
    )


def sensitivity(a, b, t, u):
    y = float(abs(a[3] - b[3]) / s.N)
    p = float(abs(a[14] - b[14]))
    grad = t[:, :, 10:13] - u[:, :, 10:13]
    arm = float(np.sqrt(np.mean(grad**2)))
    peak = float(abs(grad).max())
    return dict(
        energy_per_molecule=y,
        pressure=p,
        rms=arm,
        peak=peak,
        passed=bool(y <= 0.0003 and p <= 2.0 and arm <= 0.001 and peak <= 0.01),
    )


def source(root, stage, stamp):
    h = read(root / "inputs" / stage / "index.json", stamp)
    if (
        h["spec"] != cells.SPEC
        or h["geometry"] != GEOMETRY
        or digest(root / "records/geometry.npz") != GEOMETRY
        or h["code"] != digest(Path(cells.__file__))
        or h["stage"] != stage
        or h["verified"] != cells.PROOF
        or h["helper"] != digest(Path(s.__file__))
        or not stamp
    ):
        raise ValueError("Invalid water provenance")
    return h


def test(root):
    h = source(root, "pressure", BASE)
    results = {}
    info = {}
    approved = []
    with np.load(root / "records/geometry.npz") as coords:
        first = {}
        for mesh in cells.MESH:
            rows = {}
            for g in ("initial", "warm"):
                records = []
                for suffix in ("lo", "mid", "hi"):
                    key = g + "-" + suffix
                    m, t, frame, _ = read_trial(root, h, BASE, key, mesh, coords)
                    records.append(t[0])
                    info[f"{key}-{mesh}"] = m
                    if suffix == "mid":
                        atom = frame
                check = pressure(*records)
                if mesh == 64:
                    first[g] = (records[1], atom)
                base, v = first[g]
                extra = sensitivity(records[1], base, atom, v)
                rows[g] = dict(virial=check, comparison=extra)
                print(mesh, g, check["error"], extra, flush=True)
            if all(z["passed"] for line in rows.values() for z in line.values()):
                approved.append(mesh)
            results[str(mesh)] = rows
    out = dict(
        inputs=BASE,
        criteria=cells.SPEC,
        program=digest(Path(__file__)),
        checks=results,
        metrics=info,
        approved=approved,
    )
    print(approved, save(root / "evidence/pressure.json", out))
    if 64 not in approved:
        raise ValueError("Reference pressure is inconsistent")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    test(**vars(p.parse_args()))
