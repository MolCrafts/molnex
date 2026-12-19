"""Verify every recorded LAMMPS frame and an explicit CPU availability criterion."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import system
from nonbonded.identity import digest, read, save
from rank_speed import series

LOAD = "d29c2bfca11188001daeb8f551d829e7364b2bde869b86e177d5fcb6a7423e4b"
CPU = 90.0
LIMITS = dict(
    initial=1e-10, energy=1e-4, force=1e-3, rms=1e-4, net=2e-3, torque=2e-3, position=2e-5
)


def peak(data):
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite result")
    return float(abs(data).max())


def readout(folder, trial):
    mode = trial["mode"]
    ranks = trial["ranks"]
    mesh, order, _, _ = series.parameters(mode, trial["config"])
    log = (folder / "log.lammps").read_text()
    (loop,) = re.findall(
        r"Loop time of (\S+) on " + str(ranks) + r" procs for 64 steps with 2187 atoms", log
    )
    (cpu,) = re.findall(
        r"(\S+)% CPU use with " + str(ranks) + r" MPI tasks x (?:1|no) OpenMP threads", log
    )
    if (
        not log.startswith("LAMMPS (22 Jul 2025 - Update 4)")
        or "WARNING:" in log
        or "ERROR:" in log
        or "Dangerous builds = 0" not in log
        or not 0 < float(loop) < 600
        or not 0 < float(cpu) < 110
    ):
        raise ValueError("Incomplete native run")
    columns = "Step PotEng KinEng TotEng Temp E_coul E_vdwl E_long"
    pol = mode.endswith("-P")
    high = mode != "r0-S"
    if high:
        suffix = f"bsorder {order} FFT {mesh} {mesh} {mesh}"
        if (
            "AMOEBA group count: 729" not in log
            or f"multipole: cut 12 aewald 0.36 {suffix}" not in log
            or pol != ("include mpole polar bond" in log)
            or pol
            and f"polar: cut 12 aewald 0.37 {suffix}" not in log
        ):
            raise ValueError("Unapplied solver settings")
        columns += " c_parts[4] c_parts[5]"
    elif "kspace_style pppm" not in log or "amoeba" in log.lower():
        raise ValueError("Missing charge-only PPPM")
    log_data = mp.io.read_lammps_log(folder / "log.lammps")
    (run,) = log_data.runs
    if run.thermo.columns != columns.split() or log_data.warnings:
        raise ValueError("Wrong thermo columns or warnings")
    t = run.thermo.rows
    steps = np.arange(0, 65, 16)
    np.testing.assert_array_equal(t[:, 0], steps)
    if not np.isfinite(t).all() or abs(t[0, 4] - system.T) > 1e-4:
        raise ValueError("Invalid initial temperature")
    np.testing.assert_allclose(t[:, 1], t[:, 5:8].sum(1), rtol=0, atol=1e-8)
    np.testing.assert_allclose(t[:, 3], t[:, 1] + t[:, 2], rtol=0, atol=1e-8)
    if high:
        np.testing.assert_allclose(t[:, 5], t[:, 8:10].sum(1), rtol=0, atol=1e-8)
        if (pol and np.any(t[:, 9] >= 0)) or (not pol and np.any(t[:, 9])):
            raise ValueError("Unexpected polar energy")
    keys = "id mol_id type_id charge xu yu zu fx fy fz".split()
    arrays = []
    with mp.io.lammps.LammpsDumpReader(folder / "frames.dump") as dump:
        for frame, step in zip(dump, steps, strict=True):
            if frame.meta["timestep"] != step or frame["atoms"].keys() != keys:
                raise ValueError("Unexpected trajectory")
            np.testing.assert_allclose(
                frame.box.matrix, np.eye(3) * system.BOX, atol=1e-10, rtol=0.0
            )
            data = np.column_stack([frame["atoms"][k] for k in keys])
            np.testing.assert_array_equal(data[:, 0], np.arange(1, 2188))
            np.testing.assert_array_equal(data[:, 1], np.repeat(np.arange(1, 730), 3))
            np.testing.assert_array_equal(data[:, 2], np.tile([1, 2, 2], 729))
            arrays.append(data[:, 3:].reshape(729, 3, 7))
    arrays = np.stack(arrays)
    x = arrays[..., 1:4]
    delta = x - np.roll(x, 1, axis=2)
    lengths = mp.op.vector_lengths(delta)
    deviation = peak(lengths - lengths[0])
    drift = peak(t[:, 3] - t[0, 3]) / 729
    if not np.isfinite(arrays).all() or deviation >= 1e-7 or drift >= 0.002:
        raise ValueError(("Rigid NVE", deviation, drift))
    cost = dict(
        loop=float(loop),
        ms=1000.0 * float(loop) / 64,
        cpu=float(cpu),
        drift=drift,
        rigid=deviation,
        breakdown={
            k: float(v) for k, v in re.findall(r"(Mpole|Induce|Polar)\s+time:\s+(\S+)", log)
        },
    )
    return arrays, t, cost


def comparison(a, b):
    raw, t, stats = a
    ref, original, _ = b
    np.testing.assert_array_equal(raw[..., 0], ref[..., 0])
    x, f = raw[..., 1:4], raw[..., 4:]
    x0, f0 = ref[..., 1:4], ref[..., 4:]
    dx = (
        mp.Box.cube(system.BOX)
        .delta(x0.reshape(-1, 3), x.reshape(-1, 3), minimum_image=True)
        .reshape(x.shape)
    )
    df = f - f0

    def torques(x, f):
        local, _ = mp.op.center_points(x.reshape(-1, 3, 3))
        return np.cross(local.reshape(x.shape), f).sum(2)

    torque = torques(x, f)
    baseline = torques(x0, f0)
    errors = dict(
        initial=peak(dx[0]),
        energy=peak(t[:, 1] - original[:, 1]) / 729,
        force=peak(df),
        rms=float(np.sqrt(np.mean(df**2))),
        net=peak(df.sum(2)),
        torque=peak(torque - baseline),
        position=peak(dx),
    )
    if set(errors) != set(LIMITS):
        raise ValueError("Missing check")
    return dict(
        **stats,
        errors=errors,
        first_force=peak(df[0]),
        first_rms=float(np.sqrt(np.mean(df[0] ** 2))),
        passed=all(v <= LIMITS[k] for k, v in errors.items()),
    )


def select(results):
    selection = {}
    for mode in series.MODES:
        options = [
            (r["ms"], not r["trial"]["config"].endswith("default"), r["trial"]["config"])
            for r in results.values()
            if r["trial"]["mode"] == mode and r["passed"]
        ]
        if not options:
            raise ValueError(("No passing candidate", mode))
        selection[mode] = min(options)[2]
    return selection


def aggregate(results, chosen):
    def size(a):
        return dict(
            values=a.tolist(),
            minimum=float(a.min()),
            median=float(np.median(a)),
            maximum=float(a.max()),
        )

    data = {}
    for mode in series.MODES:
        row = {}
        for quantity in ("ms", "elapsed"):

            def collect(config, np_):
                return np.array(
                    [
                        results[series.trial(mode, config, seed, np_)["name"]][quantity]
                        for seed in series.SEEDS
                    ]
                )

            one = collect("strict", 1)
            four = collect("strict", 4)
            new = collect(chosen[mode], 4)
            row[quantity] = dict(
                single=size(one),
                parallel=size(four),
                selected=size(new),
                ranks=size(one / four),
                solver=size(four / new),
                combined=size(one / new),
            )
        data[mode] = row
    return data


def audit(a):
    if (
        digest(a.root / "evidence/cpu.md") != LOAD
        or digest(a.root / "evidence/spec.md") != series.SPEC
    ):
        raise ValueError("Wrong review protocol")
    baseline = series.roster(a.source, a.original)
    index = read(a.path / "index.json", a.sha)
    if (
        index["spec"] != series.SPEC
        or index["source"] != series.BASE
        or index["reference"] != series.RESULTS
        or index["series"] != digest(Path(series.__file__))
        or index["driver"] != digest(importlib.util.find_spec("native_rank_speed").origin)
    ):
        raise ValueError("Changed source")
    choice = series.selection(a.root, index["selection"], index["approval"])
    phase = "pilot" if choice is None else "timing"
    if phase != index["phase"]:
        raise ValueError("Phase mismatch")
    verified = {}
    reference = {}
    for trial in series.runs(choice):
        name = trial["name"]
        tag = trial["source"]
        obs = index["records"][name]
        folder = a.path / name
        if obs["trial"] != trial or read(folder / "record.json") != obs:
            raise ValueError("Missing or altered run")
        row = dict(trial=trial, passed=False)
        if obs["passed"]:
            files = series.content(a.source, baseline[tag], trial["config"])
            if (
                obs["inputs"] != {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
                or any(digest(folder / k) != v for k, v in obs["inputs"].items())
                or digest(folder / "frames.dump") != obs["dump"]
                or digest(folder / "log.lammps") != obs["log"]
            ):
                raise ValueError(("Modified native output", name))
            if tag not in reference:
                reference[tag] = readout(
                    a.source / "timed1" / tag,
                    series.trial(trial["mode"], "strict", trial["seed"], 1),
                )
            row.update(
                comparison(readout(folder, trial), reference[tag]), elapsed=obs["elapsed"]
            )
        else:
            row.update(error=obs["error"])
        print(
            name,
            row["passed"],
            row.get("cpu"),
            row.get("ms"),
            row.get("errors", row.get("error")),
        )
        verified[name] = row
    if set(verified) != set(index["records"]):
        raise ValueError("Unexpected results")
    reliable = all(r.get("cpu", 0) >= CPU for r in verified.values())
    numerical = all(
        r["passed"]
        for r in verified.values()
        if phase == "timing" or r["trial"]["config"] == "strict"
    )
    chosen = select(verified) if choice is None and numerical else choice
    stats = aggregate(verified, chosen) if choice is not None and numerical else {}
    print(reliable, numerical, chosen)
    print(
        save(
            a.root / "evidence" / (a.path.name + ".json"),
            dict(
                index=a.sha,
                spec=series.SPEC,
                cpu_spec=LOAD,
                phase=phase,
                series=index["series"],
                driver=index["driver"],
                audit=digest(Path(__file__)),
                passed=bool(numerical and reliable),
                numerical=numerical,
                cpu=reliable,
                choice=chosen,
                records=verified,
                metrics=stats,
                limits=LIMITS,
                min_cpu=CPU,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "original", "source", "path"):
        p.add_argument(k, type=Path)
    p.add_argument("sha")
    audit(p.parse_args())
