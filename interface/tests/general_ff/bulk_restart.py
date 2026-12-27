"""Verify periodic relaxation and paired native NVE integration from an identical restart."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from bulk_md import INPUTS, N, digest, input_rows, series
from native_tables import frames

TOLERANCE = 0.2
DURATION = 1000
DT = {"fine": 0.25, "coarse": 0.5}
BASIC = """kspace_style pppm 1e-6
neigh_modify every 1 delay 0 check yes
"""
THERMO = """thermo_style custom step temp pe ke etotal press density
thermo_modify norm no lost error format float %.17g
"""


def scripts(folder):
    common, sep, _ = (folder / "system.in").read_text().partition("kspace_style ewald 1e-7")
    if not sep or "read_data system.data" not in common:
        raise ValueError("Unexpected native input")
    overrides = common.split("include system.in.settings\n")[1]

    def restore(file):
        return (
            f"read_restart {file}\n"
            + overrides
            + "neighbor 2.0 bin\n"
            + BASIC
            + "reset_timestep 0\n"
        )

    out = {
        "in.relax": common
        + BASIC
        + f"""thermo 20
thermo_style custom step pe fnorm fmax
thermo_modify norm no lost error format float %.17g
timestep 0.25
min_style fire
min_modify dmax 0.1 norm max
minimize 0.0 {TOLERANCE} 12000 24000
write_restart fire.restart
min_style cg
min_modify dmax 0.1 norm max line quadratic
minimize 0.0 {TOLERANCE} 25000 150000
write_dump all custom minimized.dump id mol type q fx fy fz modify sort id format float %.17g
write_restart relaxed.restart
""",
        "in.polish": restore("relaxed.restart")
        + f"""thermo 20
thermo_style custom step pe fnorm fmax
thermo_modify norm no lost error format float %.17g
timestep 0.1
min_style fire
min_modify dmax 0.02 norm max
minimize 0.0 {TOLERANCE} 8000 16000
write_dump all custom minimized.dump id mol type q fx fy fz modify sort id format float %.17g
write_restart relaxed.restart
""",
        "in.thermal": restore("relaxed.restart")
        + THERMO
        + """thermo 20
timestep 0.25
velocity all create 298.15 1379 mom yes rot no dist gaussian loop all
fix thermal all nvt temp 298.15 298.15 50
run 4000
unfix thermal
write_restart warm.restart
""",
    }
    for method, dt in DT.items():
        steps = int(DURATION / dt)
        out["in." + method] = (
            restore("warm.restart")
            + THERMO
            + f"""thermo {int(1 / dt)}
timestep {dt}
dump check all custom {steps} {method}.dump id mol type q xu yu zu vx vy vz
dump_modify check sort id format float %.17g
fix integrate all nve
run {steps}
"""
        )
    return out


def check_atoms(rows, expected):
    np.testing.assert_array_equal(rows[:, :3], expected[:, :3])
    np.testing.assert_allclose(rows[:, 3], expected[:, 3], atol=1e-12, rtol=0)
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite native atom state")


def relaxed(work, log, atoms, *, polish=None):
    table = frames.single_dump(
        work / "minimized.dump", frames.IDENTITY + frames.FORCE, len(atoms), pbc=[True] * 3
    )
    check_atoms(table, atoms)
    forces = np.linalg.norm(table[:, 4:7], axis=1)
    fire, trace = series(log, "Step PotEng Fnorm Fmax".split())
    stops = [s.splitlines()[0].strip() for s in log.split("Stopping criterion = ")[1:]]
    if (
        len(stops) != 2
        or stops[0] not in ("max iterations", "force tolerance")
        or trace[0, 0] != fire[-1, 0]
        or abs(trace[0, 1] - fire[-1, 1]) / N > 1e-5
    ):
        raise ValueError("Discontinuous minimization")
    final_pe = float(trace[-1, 1])
    extra = 0
    if polish is not None:
        if stops[-1] != "linesearch alpha is zero":
            raise ValueError("Extra FIRE stage requires a stalled CG line search")
        (stage,) = series(polish, "Step PotEng Fnorm Fmax".split())
        (reason,) = [
            s.splitlines()[0].strip() for s in polish.split("Stopping criterion = ")[1:]
        ]
        if stage[0, 0] != 0 or abs(stage[0, 1] - final_pe) / N > 1e-5:
            raise ValueError("CG energy changed on restart")
        extra = int(stage[-1, 0])
        final_pe = float(stage[-1, 1])
    result = dict(
        iterations=int(trace[-1, 0]) + extra,
        fire_iterations=int(fire[-1, 0]),
        cg_iterations=int(trace[-1, 0] - trace[0, 0]),
        fire_stopping=stops[0],
        fire_pe=float(fire[-1, 1]),
        cg_stopping=stops[-1],
        cg_pe=float(trace[-1, 1]),
        polish_iterations=extra,
        pe=[float(fire[0, 1]), final_pe],
        max_force=float(forces.max()),
        rms_force=float(np.sqrt(np.mean(forces**2))),
        stopping=reason if polish is not None else stops[-1],
    )
    if (
        result["stopping"] != "force tolerance"
        or result["max_force"] > TOLERANCE
        or result["pe"][1] >= result["pe"][0]
    ):
        raise ValueError(f"Relaxation did not meet the force threshold {result}")
    return result


def thermo(log):
    (rows,) = series(log, "Step Temp PotEng KinEng TotEng Press Density".split())
    np.testing.assert_allclose(rows[:, 2] + rows[:, 3], rows[:, 4], rtol=0, atol=1e-7)
    return rows


def nve(work, log, atoms, label):
    dt = DT[label]
    steps = int(DURATION / dt)
    data = thermo(log)
    np.testing.assert_array_equal(data[:, 0] * dt, np.arange(DURATION + 1))
    states = []
    with mp.io.lammps.LammpsDumpReader(work / (label + ".dump")) as dump:
        columns = frames.IDENTITY + frames.UNWRAPPED + frames.VELOCITY
        for f, step in zip(dump, (0, steps), strict=True):
            state = frames.dump_rows(f, columns, N, step=step, pbc=[True] * 3)
            check_atoms(state, atoms)
            states.append(state)
    drift = (data[:, 4] - data[0, 4]) / N
    result = dict(
        dt_fs=dt,
        steps=steps,
        initial_sha256=hashlib.sha256(states[0].tobytes()).hexdigest(),
        max_drift=float(abs(drift).max()),
        rms_drift=float(np.sqrt(np.mean(drift**2))),
        final_drift=float(drift[-1]),
        initial_energy=float(data[0, 4]),
        max_charge_change=float(abs(states[1][:, 3] - states[0][:, 3]).max()),
        drift_kcal_per_atom=drift.tolist(),
    )
    if result["max_drift"] >= 0.002:
        raise ValueError(f"Excessive NVE energy drift {result['max_drift']}")
    return result


def reuse_stalled(folder, engine, previous, work):
    """Reuse only a matching, saved minimization that stalled in CG."""
    record = json.loads((previous / "reuse.json").read_text())
    if record != dict(
        engine=digest(engine),
        inputs={k: digest(folder / k) for k in (*INPUTS, "in.relax")},
        files={
            k: digest(previous / k)
            for k in ("minimized.dump", "in.relax.log", "relaxed.restart")
        },
    ):
        raise ValueError("Changed minimization or native input")
    for k in record["files"]:
        shutil.copyfile(previous / k, work / k)
    if (
        "Stopping criterion = linesearch alpha is zero"
        not in (work / "in.relax.log").read_text()
    ):
        raise ValueError("Only a stalled CG run can be reused")


def run(folder, engine, dest, libs, stalled=None):
    dest.mkdir(exist_ok=False, parents=True)
    checked = input_rows(folder)[:, :4]
    result = dict(
        data=digest(folder / "system.data"),
        engine=digest(engine),
        atoms=N,
        tolerance=TOLERANCE,
        pppm=1e-6,
        report_fs=1,
        duration_fs=DURATION,
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in INPUTS:
            shutil.copyfile(folder / name, work / name)
        env = dict(PATH="/usr/bin:/bin", HOME=tmp, OMP_NUM_THREADS="1")
        if libs:
            env["LD_LIBRARY_PATH"] = libs
        stalled_log = None
        for name, program in scripts(folder).items():
            if name == "in.polish" and stalled_log is None:
                continue
            script = folder / name
            if script.exists() and script.read_text() != program:
                raise ValueError(f"Existing program mismatch {name}")
            if not script.exists():
                script.write_text(program)
            shutil.copyfile(script, work / name)
            status = None
            if name == "in.relax" and stalled is not None:
                reuse_stalled(folder, engine, stalled, work)
                result["stalled_input"] = digest(stalled / "reuse.json")
            else:
                status = subprocess.run(
                    [engine, "-in", name, "-screen", "none", "-log", name + ".log"],
                    env=env,
                    cwd=work,
                    capture_output=True,
                    text=True,
                    timeout=14400 if name == "in.relax" else 3600,
                )
            source = work / (name + ".log")
            log = source.read_text() if source.exists() else ""
            (dest / (name + ".log")).write_text(log)
            if (status and status.returncode) or "ERROR:" in log:
                raise ValueError((log + (status.stderr if status else ""))[-1400:])
            label = name.split(".")[1]
            if name == "in.relax" and "Stopping criterion = linesearch alpha is zero" in log:
                stalled_log = log
                first = frames.single_dump(
                    work / "minimized.dump",
                    frames.IDENTITY + frames.FORCE,
                    len(checked),
                    pbc=[True] * 3,
                )
                check_atoms(first, checked)
                result["cg_max_force"] = float(np.linalg.norm(first[:, 4:7], axis=1).max())
                print("stalled CG", result["cg_max_force"], flush=True)
                continue
            if name in ("in.relax", "in.polish"):
                label = "relax"
                try:
                    result["relax"] = relaxed(
                        work, stalled_log or log, checked, polish=log if stalled_log else None
                    )
                except (ValueError, AssertionError):
                    for save in ("fire.restart", "relaxed.restart", "minimized.dump"):
                        if (work / save).exists():
                            shutil.copyfile(work / save, dest / save)
                    raise
            elif name == "in.thermal":
                data = thermo(log)
                np.testing.assert_array_equal(data[:, 0], np.arange(0, 4001, 20))
                result["thermal"] = dict(
                    initial_PE=float(data[0, 2]),
                    final_T=float(data[-1, 1]),
                    final_energy=float(data[-1, 4]),
                )
                if abs(float(data[0, 2]) - result["relax"]["pe"][1]) / N > 1e-5:
                    raise ValueError("Relaxed energy did not survive restart")
            else:
                result[label] = nve(work, log, checked, label)
            print(
                label,
                {k: v for k, v in result[label].items() if k != "drift_kcal_per_atom"},
                flush=True,
            )
    if (
        result["coarse"]["initial_sha256"] != result["fine"]["initial_sha256"]
        or abs(result["thermal"]["final_energy"] - result["fine"]["initial_energy"]) / N > 1e-5
        or abs(result["coarse"]["initial_energy"] - result["fine"]["initial_energy"]) > 1e-7
    ):
        raise ValueError("Different NVE starting states")
    result["ratio"] = result["coarse"]["max_drift"] / result["fine"]["max_drift"]
    (dest / "checks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("ratio", result["ratio"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("input", "lmp", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--library-path")
    p.add_argument("--stalled", type=Path)
    args = p.parse_args()
    run(
        args.input.resolve(),
        args.lmp.resolve(),
        args.out.resolve(),
        args.library_path,
        args.stalled,
    )
