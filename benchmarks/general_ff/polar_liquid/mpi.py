"""Validate and summarize native MPI logs and dumps. This module does no time integration."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import audit
from liquid_check import system as s
from nonbonded.identity import digest, read, save
from polar_liquid import matched, recovery, validation

SPEC = "26e07965121d14a68e32d0600a5b0950198354a0dfcb084a525b9a0da89f4123"
DRIVER = "2f5add8435f2323e46c51378a8d804865398d04484f7f564dc5fd383ebab0172"
TOL = {
    "coordinate_A": 1e-5,
    "velocity_A_fs": 1e-6,
    "force": 1e-3,
    "poteng": 1e-3,
    "temperature_K": 1e-4,
    "pressure_atm": 0.05,
}
FIELDS = "id mol_id type_id charge xu yu zu vx vy vz fx fy fz".split()


def load_dump(path, oxygen=False):
    data = []
    with mp.io.lammps.LammpsDumpReader(path) as reader:
        for t, frame in zip((0, 64), reader, strict=True):
            if frame.meta["timestep"] != t:
                raise ValueError("Wrong step")
            f = frame["atoms"]
            keys = ["id", "xu", "yu", "zu"] if oxygen else FIELDS
            a = np.column_stack([f[k] for k in keys])
            audit.close(a[:, 0], np.arange(1, 3 * s.N + 1, 3 if oxygen else 1), 0.0)
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite trajectory")
            data.append(a[:, 1:] if oxygen else a.reshape(s.N, 3, -1))
    return np.stack(data)


def compare(a, b, x, y):
    def peak(z):
        return float(np.abs(z).max())

    diff = x - y
    metrics = dict(
        poteng=peak(a[:, 3] - b[:, 3]),
        temperature_K=peak(a[:, 1] - b[:, 1]),
        pressure_atm=peak(a[:, 14] - b[:, 14]),
        coordinate_A=peak(diff[..., 4:7]),
        velocity_A_fs=peak(diff[..., 7:10]),
        force=peak(diff[..., 10:13]),
        rms_force=float(np.sqrt(np.mean(diff[..., 10:13] ** 2))),
    )
    return dict(metrics, passed=all(metrics[k] <= v for k, v in TOL.items()))


def load(folder, bound, mode, ranks, original):
    status = read(folder / "record.json")
    if (
        status["plan"] != SPEC
        or status["code"] != DRIVER
        or status["native"] != bound
        or status["ranks"] != ranks
        or set(status["inputs"]) != set(bound)
        or set(status["files"]) != {"log.lammps", "oxygen.dump", "frames.dump"}
        or any(digest(folder / k) != v for k, v in (status["inputs"] | status["files"]).items())
        or any(k != "system.in" and status["inputs"][k] != v for k, v in bound.items())
    ):
        raise ValueError("Mismatched files or protocol")
    log = folder / "log.lammps"
    text = log.read_text()
    common = (
        "LAMMPS (22 Jul 2025 - Update 4)",
        "729 rigid bodies with 2187 atoms",
        f"with {ranks} MPI tasks x 1 OpenMP threads",
        "Dangerous builds = 0",
        "master list distance cutoff = 13.2",
    )
    if not all(v in text for v in common) or "ERROR:" in text or "WARNING:" in text:
        raise ValueError((folder, [v for v in common if v not in text]))
    if mode == "P":
        t, elapsed = validation.thermo(folder, matched.MESH, 64, s.BOX)
    else:
        if any(
            v not in text
            for v in ("G vector (1/distance) = 0.36", "grid = 36 36 36", "stencil order = 7")
        ):
            raise ValueError("Static PPPM grid changed")
        t = audit.parse(log, 64, s.BOX)
        elapsed = float(text.split("Loop time of ")[1].split()[0])
    x = load_dump(folder / "frames.dump")
    oxy = load_dump(folder / "oxygen.dump", True)
    audit.close(oxy, x[:, :, 0, 4:7], 1e-9)
    checks = [audit.frame(a, x[0, :, :, 4:7], v, status["q"]) for a, v in zip(x, t, strict=True)]
    raw = np.array([r.split() for r in recovery.rows(original / "log.lammps")[:2]], float)
    a0 = next(audit.trajectory(original / "frames.dump", s.BOX, 64, False))[1]
    base = compare(t, raw, x[:1], a0[None])
    if not base["passed"]:
        raise ValueError(("Long-run preamble", base))
    components = {}
    for k in ("Pair", "Kspace", "Neigh", "Comm", "Modify", "Output"):
        it = re.search(r"^" + k + r"\s+\|([^\n]+)$", text, re.MULTILINE)
        if it:
            parts = it[1].split("|")
            components[k] = float(parts[1])
    if not {"Pair", "Neigh", "Comm"} <= set(components):
        raise ValueError("No timing components")
    row = dict(
        step_ms=elapsed * 1000 / 64,
        loop_s=elapsed,
        total_s=status["seconds"],
        breakdown_s=components,
        start=base,
        snapshots=checks,
        raw_atm=t[:, 5].tolist(),
        molecular_atm=t[:, 14].tolist(),
        signature=digest(folder / "record.json"),
        inputs=status["inputs"],
    )
    return row, t, x


def summary(series):
    def interval(y):
        return {"median": float(np.median(y)), "min": min(y), "max": max(y)}

    out = {}
    for n in (1, 2, 4):
        measured = [series[(j, n)] for j in (1, 2, 3)]
        out[str(n)] = {
            k: interval([z[k] for z in measured]) for k in ("step_ms", "total_s", "loop_s")
        }
        rate = out["1"]["step_ms"]["median"] / out[str(n)]["step_ms"]["median"]
        out[str(n)].update(speedup=rate, efficiency=rate / n)
    return out


def run(root, static, polar, stage, proof=None):
    if digest(root / "evidence/spec.md") != SPEC:
        raise ValueError("Changed MPI protocol")
    if stage == "measure":
        before = read(root / "evidence/preflight.json", proof)
        if not proof or not before["passed"] or before["program"] != digest(Path(__file__)):
            raise ValueError("Missing preflight")
    h = matched.inputs(polar)
    cases = {
        "S": (
            static / "simulation/spline-137",
            s.reference(static, validation.cells.RECORD)["cases"]["spline-137"]["files"],
        ),
        "P": (
            polar / "trial/matched/137-36",
            h["cases"]["137"]["files"] | {"system.key": h["grids"]["36"]},
        ),
    }
    results = {}
    groups = {}
    for mode, (source, bound) in cases.items():
        series = {}
        for j in range(4 if stage == "measure" else 1):
            for n in (1, 2, 4):
                name = f"{mode}-{j}-{n}"
                row, t, x = load(root / "trial" / name, bound, mode, n, source)
                if (j, n) == (0, 1):
                    ref = t, x
                    original = row["inputs"]
                if row["inputs"] != original:
                    raise ValueError("Inputs differ between runs")
                row["comparison"] = compare(t, ref[0], x, ref[1])
                if j == 0 and stage == "measure" and row != before["cases"][name]:
                    raise ValueError("Changed preflight output")
                results[name] = series[j, n] = row
                print(name, round(row["step_ms"], 4), row["comparison"], flush=True)
        if stage == "measure":
            groups[mode] = summary(series)
            print(mode, groups[mode], flush=True)
    passed = all(k["comparison"]["passed"] for k in results.values())
    report = dict(
        plan=SPEC,
        driver=DRIVER,
        program=digest(Path(__file__)),
        stage=stage,
        preflight=proof,
        limits=TOL,
        cases=results,
        summary=groups,
        passed=passed,
    )
    print(save(root / "evidence" / (stage + ".json"), report))
    if not passed:
        raise ValueError("Numerical discrepancy")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "static", "polar"):
        p.add_argument(name, type=Path)
    p.add_argument("stage", choices=("preflight", "measure"))
    p.add_argument("--proof")
    run(**vars(p.parse_args()))
