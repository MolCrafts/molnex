"""Audit native rigid-body observables and numerical controls, without integration."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import audit as checks
from liquid_check import system as water
from nonbonded.identity import digest, read
from polar_liquid import cells, mpi, validation
from rank_cost import decks
from rank_water import prepare, series


def verified(inputs, path, case, driver, pins, permit):
    data = read(path / "status.json")
    expected = {"log.lammps", "oxygen.dump", "frames.dump"}
    if case["stage"] == "production":
        expected.update(("restart.a", "restart.b"))
    with tempfile.TemporaryDirectory() as tmp:
        reference = series.write(inputs, case, Path(tmp) / "gold")
    if (
        not data["pass_native"]
        or data["exit"]
        or data["trial"] != case
        or len(set(data["cores"])) != case["ranks"]
        or data["native"] != pins
        or data["source"] != series.BASE
        or data["plan"] != prepare.SPEC
        or data["program"] != driver
        or data["variants"] != digest(Path(series.__file__))
        or data["approval"] != permit
        or data["inputs"] != reference
        or set(data["outputs"]) != expected
        or any(digest(path / k) != v for k, v in (reference | data["outputs"]).items())
        or any((path / k).stat().st_size == 0 for k in expected)
        or any((path / k).read_bytes().strip() for k in ("stderr", "stdout"))
    ):
        raise ValueError((path, "Unverified native results"))
    return data


def thermo(path, case, box):
    steps = case["steps"]
    grid = case["grid"]
    polar = case["mode"] == "P"
    txt = (path / "log.lammps").read_text()
    order = cells.MESH[grid]
    tag = f"bsorder {order} FFT {grid} {grid} {grid}"
    match = re.findall(r"Loop time of (\S+) on (\d+) procs for (\d+) steps with 2187 atoms", txt)
    if (
        len(match) != 1
        or int(match[0][1]) != case["ranks"]
        or int(match[0][2]) != steps
        or not float(match[0][0]) > 0
        or "Dangerous builds = 0" not in txt
        or "WARNING:" in txt
        or "ERROR:" in txt
        or "AMOEBA group count: 729" not in txt
        or "729 rigid bodies with 2187 atoms" not in txt
        or txt.count("pair table, perpetual, skip from (1)") != 2
        or ("include mpole polar bond" in txt) != polar
        or "multipole: cut 12 aewald 0.36 " + tag not in txt
        or ("polar: cut 12 aewald 0.37 " + tag in txt) != polar
        or not txt.splitlines()[-1].startswith("Total wall time:")
    ):
        raise ValueError((path, "Wrong engine settings"))
    log = mp.io.read_lammps_log(path / "log.lammps")
    (run,) = log.runs
    if (
        log.version != "LAMMPS (22 Jul 2025 - Update 4)"
        or log.warnings
        or run.thermo.columns != validation.COLUMNS
    ):
        raise ValueError("Unverified solver or thermo fields")
    a = run.thermo.rows
    if (
        not np.isfinite(a).all()
        or (polar and np.any(a[:, 9] >= 0))
        or (not polar and a[:, 9].any())
    ):
        raise ValueError("Invalid energy or induction")
    checks.close(a[:, 0], np.arange(0, steps + 1, 64), 0.0)
    checks.close(a[:, 6], box**3)
    checks.close(a[:, 3], a[:, 10:13].sum(1))
    checks.close(a[:, 11], a[:, 8:10].sum(1))
    checks.close(a[:, 12:14], 0.0)
    checks.close(a[:, 4], a[:, 2] + a[:, 3])
    checks.close(a[:, 2], a[:, 1] * (water.DOF * water.KB / 2))
    checks.close(
        a[:, 14], a[:, 7] + (a[:, 15] * water.MVV2E - a[:, 16]) * water.NKTV2P / (3 * a[:, 6])
    )
    checks.close(a[0, 1], water.T if case["seed"] else 0.0, 1e-9)
    return a, float(match[0][0])


def trajectory(path, box, steps, oxygen):
    if steps == series.SMOKE:
        return dict(zip([0, steps], mpi.load_dump(path, oxygen), strict=True))
    return dict(checks.trajectory(path, box, steps, oxygen))


def trial(inputs, dest, case, driver, pins, permit=None):
    path = dest / case["stage"] / case["name"]
    data = verified(inputs, path, case, driver, pins, permit)
    folder, _, coords = inputs
    q = read(folder / "parameters.json")["templates"]["water"]["q"]
    start, box = series.adjustment(coords[case["base"]], case["probe"])
    velocity = coords[str(case["seed"])] if case["seed"] else 0.0
    t, duration = thermo(path, case, box)
    steps = case["steps"]
    full = trajectory(path / "frames.dump", box, steps, False)
    oxy = trajectory(path / "oxygen.dump", box, steps, True)
    checks.close(full[0][:, :, 4:7], start, 1e-10)
    checks.close(full[0][:, :, 7:10], velocity, 1e-9)
    results = []
    for step, x in full.items():
        checks.close(oxy[step], x[:, 0, 4:7], 1e-11)
        results.append(checks.frame(x, start, t[step // 64], q))
    record = {k: max(line[k] for line in results) for k in results[0]}
    record.update(
        status=digest(path / "status.json"),
        elapsed=data["seconds"],
        loop=duration,
        step_ms=1000 * duration / steps if steps else None,
        snapshots=len(full),
        samples=len(t),
        oxygen=len(oxy),
        Tmin=float(t[:, 1].min()),
        Tmax=float(t[:, 1].max()),
        Tend=float(t[-1, 1]),
        cores=data["cores"],
    )
    if steps:
        record["stable"] = 0.0 < record["Tmin"] <= record["Tmax"] < 1500.0 and record["Tend"] > 50.0
    return record, t, np.stack(list(full.values())), np.stack(list(oxy.values()))


def boundary(rows):
    base = rows["base"]
    t = base[1][0]
    atom = base[2][0, 0]
    x = atom[:, 4:7]
    f = atom[:, 10:13]
    terms = np.stack([f.sum(0), np.cross(x - x.mean(0), f).sum(0)]) @ decks.AXIS
    approx = [
        (rows[k + "lo"][1][0, 3] - rows[k + "hi"][1][0, 3]) / (2 * decks.STEP)
        for k in ("shift", "turn")
    ]
    diff = np.abs(terms - approx)
    virial = validation.pressure(rows["lo"][1][0], t, rows["hi"][1][0])
    return dict(
        energy_kcal_mol=float(t[3] / water.N),
        pressure=virial,
        analytical=terms.tolist(),
        numerical=approx,
        force=float(diff[0]),
        torque=float(diff[1]),
        passed=bool(diff.max() < 0.002 and virial["passed"]),
    )
