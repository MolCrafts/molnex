"""Fixed initial positions and velocities, two timesteps and two table lengths."""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import molpy as mp
import numpy as np
from periodic_verify import N, digest, input_data, read

from bulk_md import series
from native_cloud import execute, stage
from native_grid import relocate, save
from native_tables import frames


def run(opts, grid, dt):
    path = opts.out / str(grid) / str(dt)
    path.mkdir(parents=True)
    xyz = np.load(opts.grid / "cloud8000/xyz.npy")
    if (
        digest(opts.grid / "cloud8000/xyz.npy")
        != read(opts.grid / "cloud8000/report.json")["coordinates"]
    ):
        raise ValueError("Changed start")
    steps = round(250.0 / dt)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage(opts.decks / "cloud", work)
        relocate(work, xyz, grid)
        prefix, sep, _ = (work / "system.in").read_text().partition("kspace_style ewald 1e-7")
        if not sep:
            raise ValueError("Long range input")
        recipe = (
            prefix
            + f"""kspace_style pppm 1e-6
neigh_modify every 1 delay 0 check yes
thermo_style custom step temp pe ke etotal press
thermo_modify norm no lost error format float %.17g
thermo {steps // 500}
timestep {dt}
velocity all create 298.15 9281 mom yes rot no dist gaussian loop all
fix propagate all nve
dump book all custom {steps} state.dump id mol type q xu yu zu vx vy vz
dump_modify book sort id format float %.17g
run {steps}
"""
        )
        (work / "in.steps").write_text(recipe)
        (path / "in.steps").write_text(recipe)
        log = execute(work, opts.engine, opts.library_path, "in.steps", path)
        (rows,) = series(log, "Step Temp PotEng KinEng TotEng Press".split())
        np.testing.assert_array_equal(rows[:, 0], np.arange(0, steps + 1, steps // 500))
        np.testing.assert_allclose(rows[:, 2] + rows[:, 3], rows[:, 4], atol=1e-8, rtol=0)
        drift = float(abs(rows[:, 4] - rows[0, 4]).max() / N)
        if not drift < 0.002:
            raise ValueError(("Energy drift", grid, dt, drift))
        atoms = input_data(opts.decks / "cloud")[0]
        states = []
        with mp.io.lammps.LammpsDumpReader(work / "state.dump") as dump:
            for f, step in zip(dump, (0, steps), strict=True):
                a = frames.dump_rows(
                    f,
                    frames.IDENTITY + frames.UNWRAPPED + frames.VELOCITY,
                    N,
                    step=step,
                    pbc=[True] * 3,
                )
                np.testing.assert_array_equal(a[:, :4], atoms[:, :4])
                states.append(a)
        np.testing.assert_allclose(states[0][:, 4:7], xyz, rtol=0, atol=1e-11)
        target = path / "record.npz"
        np.savez_compressed(target, start=states[0], end=states[-1], series=rows)
    report = dict(
        grid=grid,
        dt=dt,
        steps=steps,
        max_drift=drift,
        end_drift=float((rows[-1, 4] - rows[0, 4]) / N),
        start_K=float(rows[0, 1]),
        end_K=float(rows[-1, 1]),
        range_K=[float(rows[:, 1].min()), float(rows[:, 1].max())],
        start_energy=float(rows[0, 4]),
        record=digest(target),
    )
    print(report, flush=True)
    return report, states[0]


def main(opts):
    shortest = read(opts.grid / "selection.json")["shortest"]
    if shortest != 2049 or shortest not in read(opts.grid / "holdout.json")["passing"]:
        raise ValueError("Unverified table length")
    opts.engine = opts.engine.resolve()
    with ThreadPoolExecutor(max_workers=opts.workers) as p:
        jobs = [p.submit(run, opts, k, dt) for k in (16385, shortest) for dt in (0.25, 0.125)]
        records, states = zip(*(j.result() for j in jobs), strict=True)
    for a in states[1:]:
        np.testing.assert_array_equal(a, states[0])
    if np.ptp([r["start_energy"] for r in records]) >= 1e-3:
        raise ValueError("Mismatched start energy")
    save(
        opts.out / "checks.json",
        dict(engine=digest(opts.engine), start_equal=True, steps=records),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("decks", "grid", "engine", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--library-path", default="")
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args())
