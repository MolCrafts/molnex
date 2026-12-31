"""Run a standalone periodic LAMMPS round trip with static files, MolPy and NumPy for QA."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from native_tables import frames

N = 7800
DT = 0.25
STEPS = 4000
INPUTS = ("system.in.init", "system.in.settings", "system.data")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def programs(folder):
    script = (folder / "system.in").read_text()
    prefix, sep, _ = script.partition("kspace_style ewald 1e-7")
    if not sep or "read_data system.data" not in prefix:
        raise ValueError("Use a registered periodic input")

    def static(form):
        return f"""kspace_style {form} 1e-7
thermo_style custom step atoms pe ecoul elong
thermo_modify norm no lost error format float %.17g
run 0
write_dump all custom {form}.dump id q fx fy fz modify sort id format float %.17g
"""

    return {
        "in.compare": prefix + static("ewald") + static("pppm"),
        "in.dynamics": prefix
        + f"""kspace_style pppm 1e-5
neigh_modify every 1 delay 0 check yes
thermo 10
thermo_style custom step temp pe ke etotal press density
thermo_modify norm no lost error format float %.17g
timestep {DT}
min_style fire
min_modify dmax 0.1
minimize 0.0 0.2 400 2400
reset_timestep 0
velocity all create 298.15 1379 mom yes rot no dist gaussian loop all
dump sample all custom 1000 trajectory.dump id mol type q xu yu zu
dump_modify sample sort id format float %.17g
fix thermal all nvt temp 298.15 298.15 50
run {STEPS}
unfix thermal
fix integrate all nve
run {STEPS}
""",
    }


def series(log, header):
    parts = []
    active = False
    for line in log.splitlines():
        cols = line.split()
        if cols == header:
            parts.append([])
            active = True
        elif cols[:3] == ["Loop", "time", "of"]:
            active = False
        elif active and len(cols) == len(header) and cols[0].isdecimal():
            parts[-1].append(list(map(float, cols)))
    data = [np.asarray(part) for part in parts]
    if not data or not all(v.size and np.isfinite(v).all() for v in data):
        raise ValueError("Unexpected or non-finite thermo output")
    return data


def evaluate_static(work, log, q):
    obs = series(log, "Step Atoms PotEng E_coul E_long".split())
    if len(obs) != 2 or any(len(v) != 1 or v[0, 1] != N for v in obs):
        raise ValueError("Incomplete static evaluation")
    diff = obs[1][0, 2] - obs[0][0, 2]
    force = []
    for k in ("ewald", "pppm"):
        table = frames.single_dump(
            work / (k + ".dump"), ("id", "charge") + frames.FORCE, N, pbc=[True] * 3
        )
        np.testing.assert_allclose(table[:, 1], q, atol=1e-12, rtol=0)
        force.append(table[:, 2:])
    error = np.linalg.norm(force[0] - force[1], axis=1)
    rms = float(np.sqrt(np.mean(error**2)))
    result = dict(
        ewald=float(obs[0][0, 2]),
        pppm=float(obs[1][0, 2]),
        delta_kcal_per_atom=float(diff / N),
        force_rms=rms,
        force_max=float(error.max()),
        tolerance=1e-7,
    )
    if not (abs(diff / N) < 1e-4 and rms < 2e-4):
        raise ValueError(result)
    return result


def trajectory(work, rows):
    times = []
    change = 0.0
    with mp.io.lammps.LammpsDumpReader(work / "trajectory.dump") as dump:
        for f in dump:
            times.append(int(f.meta["timestep"]))
            table = frames.dump_rows(f, frames.IDENTITY + frames.UNWRAPPED, N, pbc=[True] * 3)
            np.testing.assert_array_equal(table[:, :3], rows[:, :3])
            change = max(change, float(np.abs(table[:, 3] - rows[:, 3]).max()))
    if change > 1e-12 or times != list(range(0, 2 * STEPS + 1, 1000)):
        raise ValueError((times, change))
    return dict(timesteps=times, max_charge_change=change)


def evaluate_dynamics(work, log, rows):
    data = series(log, "Step Temp PotEng KinEng TotEng Press Density".split())
    if len(data) != 3:
        raise ValueError("Unexpected run count")
    mini, nvt, nve = data
    for j, v in enumerate((nvt, nve)):
        np.testing.assert_array_equal(v[:, 0], np.arange(j * STEPS, (j + 1) * STEPS + 1, 10))
        np.testing.assert_allclose(v[:, 2] + v[:, 3], v[:, 4], atol=1e-7, rtol=0)
    loops = re.findall(
        r"Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms", log
    )
    if len(loops) < 2 or any(
        (int(p), int(s), int(n)) != (1, STEPS, N) for _, p, s, n in loops[-2:]
    ):
        raise ValueError(f"Missing LAMMPS timings {loops}")
    change = nve[:, 4] - nve[0, 4]
    drift = float(np.abs(change).max() / N)
    result = dict(
        **trajectory(work, rows),
        step_fs=DT,
        steps_each=STEPS,
        minimization=dict(
            iterations=int(mini[-1, 0]),
            pe_before=float(mini[0, 2]),
            pe_after=float(mini[-1, 2]),
        ),
        density_g_cm3=float(nve[0, 6]),
        nve_temperature_range_K=[float(nve[:, 1].min()), float(nve[:, 1].max())],
        max_abs_drift_kcal_per_atom=drift,
        final_drift_kcal_per_atom=float(change[-1] / N),
        loop_seconds=[float(v[0]) for v in loops[-2:]],
        columns=["step", "T_K", "PE", "KE", "total", "pressure_atm", "rho_g_cm3"],
        nvt=nvt.tolist(),
        nve=nve.tolist(),
    )
    if not drift < 0.002 or mini[-1, 2] > mini[0, 2]:
        raise ValueError("Excessive drift or failed relaxation")
    return result


def input_rows(folder):
    rows = frames.sites(frames.numbered(folder / "system.data", N))
    molecules = rows[:, 1].astype(np.int64)
    if not np.array_equal(np.unique(molecules), np.arange(1, 1001)):
        raise ValueError("Expected 1,000 distinct molecular IDs")
    charges = np.bincount(molecules, weights=rows[:, 3])[1:]
    if abs(charges.sum()) > 1e-9 or np.max(abs(charges - np.rint(charges))) > 1e-10:
        raise ValueError("Wrong component charge")
    return rows


def run(folder, lmp, dest, libs):
    if (folder / "manifest.json").is_file():
        expected = json.loads((folder / "manifest.json").read_text())["files"]
        for name in (*INPUTS, "system.in"):
            if digest(folder / name) != expected[name]:
                raise ValueError(f"Modified input {name}")
    rows = input_rows(folder)
    dest.mkdir(exist_ok=False, parents=True)
    result = dict(
        engine=digest(lmp),
        data=digest(folder / "system.data"),
        molecules=len(np.unique(rows[:, 1])),
        atoms=N,
    )
    for script, source in programs(folder).items():
        entry = folder / script
        if entry.exists() and entry.read_text() != source:
            raise ValueError("Unexpected input")
        if not entry.exists():
            entry.write_text(source)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            for name in (*INPUTS, script):
                shutil.copyfile(folder / name, work / name)
            env = dict(PATH="/usr/bin:/bin", HOME=str(work), OMP_NUM_THREADS="1")
            if libs:
                env["LD_LIBRARY_PATH"] = libs
            proc = subprocess.run(
                [lmp, "-in", script, "-screen", "none"],
                cwd=work,
                env=env,
                timeout=3600,
                capture_output=True,
                text=True,
            )
            log = (work / "log.lammps").read_text() if (work / "log.lammps").is_file() else ""
            (dest / (script + ".log")).write_text(log)
            if proc.returncode or "ERROR:" in log:
                raise ValueError((log + proc.stderr)[-1000:])
            if script == "in.compare":
                result["static"] = evaluate_static(work, log, rows[:, 3])
                print(result["static"], flush=True)
            else:
                result["dynamics"] = evaluate_dynamics(work, log, rows)
                print(
                    {k: v for k, v in result["dynamics"].items() if k not in ("nvt", "nve")},
                    flush=True,
                )
    (dest / "checks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "lmp", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--library-path")
    args = p.parse_args()
    run(args.folder.absolute(), args.lmp.absolute(), args.dest.absolute(), args.library_path)
