"""Compare and time native spline grids without changing the short-range model."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
from periodic_verify import BOX, N, digest, input_data, read, reference

from bulk_md import series
from native_cloud import execute, stage
from native_tables import frames

CANDIDATES = (513, 1025, 2049, 4097, 8193, 16385)
TRAIN_GEOMETRIES = ("initial", "point8000", "cloud0000")
HOLDOUT = "cloud8000"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def extract(decks, traj, tag):
    if tag == "initial":
        return input_data(decks / "cloud")[0][:, 4:7]
    arm = tag[:-4]
    t = int(tag[-4:])
    data, _ = input_data(decks / arm)
    with mp.io.lammps.LammpsDumpReader(traj / arm / "trajectory.dump") as dump:
        if t % 1000 or len(dump) <= t // 1000:
            raise ValueError("Missing requested snapshot")
        for step in range(0, t + 1, 1000):
            frame = frames.dump_rows(
                dump[step // 1000],
                frames.IDENTITY + frames.UNWRAPPED,
                N,
                step=step,
                box=mp.Box.cube(BOX),
            )
            np.testing.assert_array_equal(frame[:, :4], data[:, :4])
    return frame[:, 4:7]


def relocate(work, x, grid):
    path = work / "system.data"
    path.write_bytes(frames.relocate(path, x))
    if grid:
        settings = work / "system.in.settings"
        key = " table spline 16385\n"
        text = settings.read_text()
        if text.count(key) != 1 or grid not in CANDIDATES:
            raise ValueError("Expected original spline configuration")
        settings.write_text(text.replace(key, f" table spline {grid}\n"))


def evaluate(decks, engine, libs, x, grid, out, timing=False):
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage(decks / ("cloud" if grid else "point"), work)
        relocate(work, x, grid)
        common, sep, _ = (work / "system.in").read_text().partition("kspace_style ewald 1e-7")
        if not sep:
            raise ValueError("Cannot locate long-range declaration")
        recipe = (
            """kspace_style pppm 1e-5
timestep 0.25
fix hold all move linear 0.0 0.0 0.0 units box
"""
            if timing
            else """kspace_style pppm 1e-7
fix hold all nve
"""
        )
        program = (
            common
            + recipe
            + """thermo 1
thermo_style custom step atoms pe evdwl ecoul elong
thermo_modify norm no lost error format float %.17g
"""
            + ("run 3\nrun 24\n" if timing else "run 0\n")
            + "write_dump all custom terms.dump id q x y z fx fy fz "
            "modify sort id format float %.17g\n"
        )
        (work / "in.grid").write_text(program)
        log = execute(work, engine, libs, "in.grid", out)
        report = series(log, "Step Atoms PotEng E_vdwl E_coul E_long".split())
        if [len(s) for s in report] != ([4, 25] if timing else [1]):
            raise ValueError("Unexpected thermo samples")
        joined = np.concatenate(report)
        if np.ptp(joined[:, 2:], axis=0).max() >= 1e-8 or not np.all(joined[:, 1] == N):
            raise ValueError("A stationary energy component has changed")
        atom = frames.single_dump(
            work / "terms.dump",
            ("id", "charge") + frames.POSITION + frames.FORCE,
            N,
            box=mp.Box.cube(BOX),
        )
        np.testing.assert_array_equal(atom[:, :2], input_data(decks / "point")[0][:, [0, 3]])
        delta = mp.Box.cube(BOX).delta(x, atom[:, 2:5], minimum_image=True)
        np.testing.assert_allclose(delta, 0.0, atol=1e-11, rtol=0.0)
        values = joined[-1, 2:]
        force = atom[:, 5:]
        np.savez_compressed(out / "obs.npz", values=values, force=force)
        if timing:
            times = re.findall(
                r"Loop time of (\S+) on 1 procs for 24 steps with 7800 atoms", log
            )
            if len(times) != 1:
                raise ValueError("Invalid timing")
            return 1e3 * float(times[0]) / 24
        return values, force


def check_case(root, decks, engine, libs, tag, values):
    case = root / tag
    x = np.load(case / "xyz.npy")
    a, b = input_data(decks / "cloud")
    a[:, 4:7] = x
    types = read(decks / "cloud/sites.json")["types"]
    f, summary = reference(a, b, types)
    np.save(case / "ref_force.npy", f)
    base, f0 = evaluate(decks, engine, libs, x, 0, case / "0")
    result = {"reference": summary, "grids": {}, "coordinates": digest(case / "xyz.npy")}
    for grid in values:
        v, force = evaluate(decks, engine, libs, x, grid, case / str(grid))
        np.testing.assert_allclose(v[2:], base[2:], rtol=0, atol=1e-8)
        delta = v[0] - base[0]
        if abs(delta - (v[1] - base[1])) > 1e-8:
            raise ValueError("Unexpected change outside the short-range term")
        err = abs(float(delta - summary["total"]))
        diff = force - f0 - f
        peak = float(abs(diff).max())
        result["grids"][str(grid)] = dict(
            energy=err,
            peak=peak,
            rms=float(np.sqrt(np.mean(np.sum(diff**2, axis=1)))),
            passed=err < 0.001 and peak < 0.0001,
        )
        print(tag, grid, err, peak, flush=True)
    save(case / "report.json", result)
    return result


def measure(opts, chosen):
    root = opts.root
    bench = root / "timing"
    bench.mkdir()
    x = np.load(root / "point8000" / "xyz.npy")
    keys = sorted({0, chosen, CANDIDATES[-1]})
    times = {k: [] for k in keys}
    rng = random.Random(472)
    rng.shuffle(keys)
    order = []
    for trial in range(5):
        cycle = keys[trial % len(keys) :] + keys[: trial % len(keys)]
        if trial >= 3:
            cycle = cycle[::-1]
        order.append(cycle)
        for grid in cycle:
            dest = bench / str(trial) / str(grid)
            ms = evaluate(
                opts.decks, opts.engine, opts.library_path, x, grid, dest, timing=True
            )
            if trial:
                with (
                    np.load(bench / "0" / str(grid) / "obs.npz") as a,
                    np.load(dest / "obs.npz") as b,
                ):
                    for name in ("values", "force"):
                        np.testing.assert_array_equal(a[name], b[name])
            times[grid].append(ms)
            print("timing", trial, grid, ms, flush=True)
    medians = {k: float(np.median(v)) for k, v in times.items()}
    result = dict(
        one_cpu=len(os.sched_getaffinity(0)) == 1,
        engine=digest(opts.engine),
        order=order,
        trials_ms=times,
        medians_ms=medians,
        speedup=medians[CANDIDATES[-1]] / medians[chosen],
        ratio_to_point=medians[chosen] / medians[0],
    )
    save(bench / "report.json", result)
    print(result, flush=True)


def main(opts):
    root = opts.root
    if opts.mode in ("select", "holdout"):
        tags = TRAIN_GEOMETRIES if opts.mode == "select" else (HOLDOUT,)
        grids = (
            CANDIDATES
            if opts.mode == "select"
            else sorted({CANDIDATES[-1], read(root / "selection.json")["shortest"]})
        )
        results = []
        for tag in tags:
            dest = root / tag
            x = extract(opts.decks, opts.trajectories, tag)
            dest.mkdir(parents=True)
            np.save(dest / "xyz.npy", x)
            results.append(
                check_case(root, opts.decks, opts.engine, opts.library_path, tag, grids)
            )
        passing = [k for k in grids if all(d["grids"][str(k)]["passed"] for d in results)]
        if not passing:
            raise ValueError("No qualifying grid")
        out = dict(
            cases=list(tags),
            tested=list(grids),
            passing=passing,
            shortest=passing[0],
            engine=digest(opts.engine),
        )
        save(root / ("selection.json" if opts.mode == "select" else "holdout.json"), out)
        print(out, flush=True)
    elif opts.mode == "timing":
        if len(os.sched_getaffinity(0)) != 1:
            raise ValueError("Pin the timed process to one available CPU")
        measure(opts, read(root / "selection.json")["shortest"])
    else:
        for tag in (*TRAIN_GEOMETRIES, HOLDOUT):
            x = extract(opts.decks, opts.trajectories, tag)
            np.testing.assert_array_equal(x, np.load(root / tag / "xyz.npy"))
        print("All benchmark coordinates verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["select", "timing", "holdout", "check"])
    for key in ("decks", "trajectories", "engine", "root"):
        p.add_argument(key, type=Path)
    p.add_argument("--library-path", default="")
    main(p.parse_args())
