"""Run a short, paired time-step check with one frozen charge table per system."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_tables import frames
from native_tables.frames import patch
from packed import sha
from parameterize import build
from train import read_json, save_json

DT = {"coarse": 0.2, "fine": 0.1}
DURATION = 200.0


def prepare(source, folder, dt):
    folder.mkdir(parents=True, exist_ok=False)
    frame = frames.numbered(source / "system.data")
    frame.box = mp.Box.cube(32.0)
    data = frames.encode(frame, amoeba=False)
    # Amber's prmtop writes a finite number of significant digits. Restore
    # per-molecule integer totals after this serialization, before Ewald.
    a = frame["atoms"]
    updated = {}
    corrections = {}
    for m in np.unique(a["mol_id"]):
        ids = a["mol_id"] == m
        q = a["charge"][ids]
        net = float(q.sum())
        if abs(net - round(net)) > 1e-8:
            raise ValueError("Beyond conversion rounding")
        shift = (round(net) - net) / len(q)
        corrections[int(m)] = dict(before=net, target=round(net), per_atom_e=shift)
        updated.update({int(i): float(v + shift) for i, v in zip(a["id"][ids], q, strict=True)})
    save_json(corrections, folder / "rounding.json")
    (folder / "system.data").write_bytes(patch(data, updated))
    settings = (source / "system.in.settings").read_text()
    settings, n = re.subn(
        r"(?m)^pair_style lj/cut/coul/cut .+$", "pair_style lj/cut/coul/long 12", settings
    )
    if n != 1:
        raise ValueError("Unexpected pair style")
    (folder / "system.in.settings").write_text(settings)
    (folder / "system.in.init").write_text(
        "units real\natom_style full\nboundary p p p\nneighbor 2.0 nsq\n"
    )
    dielectric = next(
        t
        for t in (source / "system.in").read_text().splitlines()
        if t.startswith("dielectric ")
    )
    (folder / "system.in").write_text(f"""include system.in.init
read_data system.data
include system.in.settings
{dielectric}
pair_modify shift yes table 0
kspace_style ewald 1e-8
neigh_modify every 1 delay 0 check yes
velocity all create 200 1379 mom yes rot no dist gaussian loop all
timestep {dt}
fix integrate all nve
thermo 1
thermo_style custom step atoms temp pe ke etotal ecoul elong
thermo_modify norm no lost error format float %.17g
dump frames all custom 1 trajectory.dump id q xu yu zu vx vy vz
dump_modify frames sort id format float %.17g
run {round(DURATION / dt)}
""")


def assess(folder, dt):
    n = round(DURATION / dt)
    log = mp.io.read_lammps_log(folder / "log.lammps").runs
    if len(log) != 1:
        raise ValueError("Expected a single NVE trajectory")
    rows = log[0].thermo
    np.testing.assert_array_equal(rows["Step"], np.arange(n + 1))
    if np.any(np.asarray(rows["Atoms"]) != 39):
        raise ValueError("Lost atoms")
    energy = np.asarray(rows["TotEng"])
    if not np.isfinite(energy).all():
        raise ValueError("Non-finite energies")
    data = mp.io.read_lammps_data(folder / "system.data", atom_style="full")["atoms"]
    order = np.argsort(data["id"])
    q = data["charge"][order]
    if abs(q.sum()) > 1e-10:
        raise ValueError("Cell is not neutral")
    start = None
    motion = 0.0
    with mp.io.lammps.LammpsDumpReader(folder / "trajectory.dump") as dump:
        fields = ("id", "charge") + frames.UNWRAPPED + frames.VELOCITY
        for step, item in zip(range(n + 1), dump, strict=True):
            frame = frames.dump_rows(item, fields, 39, step=step, box=mp.Box.cube(32.0))
            np.testing.assert_array_equal(frame[:, 1], q)
            if start is None:
                start = frame[:, 2:].copy()
            motion = max(motion, float(np.max(np.abs(frame[:, 2:5] - start[:, :3]))))
    if motion <= 1e-4:
        raise ValueError("Stationary trajectory")
    delta = energy - energy[0]
    return dict(
        dt_fs=dt,
        steps=n,
        atoms=39,
        temperature_initial_K=float(rows["Temp"][0]),
        motion_max_A=motion,
        net_e=float(q.sum()),
        charge_change=0.0,
        initial_energy=float(energy[0]),
        max_abs_drift=float(abs(delta).max()),
        final_drift=float(delta[-1]),
        rms_drift=float(np.sqrt(np.mean(delta**2))),
        time_series_stride=round(1 / dt),
        energy_delta_each_fs=delta[:: round(1 / dt)].tolist(),
        inputs={
            p: sha(folder / p)
            for p in ("system.in", "system.in.init", "system.in.settings", "system.data")
        },
    ), start


def run(example, runs, output, lmp, library_path=None, *, candidate="b6"):
    if candidate not in ("b6", "b5all"):
        raise ValueError("Unknown comparison model")
    output.mkdir(parents=True, exist_ok=False)
    req = read_json(example / "templates.json")
    req.update(
        interactions=["electrostatics"],
        electrostatics=dict(permanent_rank=0, polarization=False, penetration=False),
    )
    save_json(req, output / "request.json")
    out = dict(
        duration_fs=DURATION,
        units="kcal/mol",
        engine=sha(lmp),
        models={},
        results={},
        test="Short periodic NVE. No thermostat or model callback.",
    )
    start = None
    for label, dt in DT.items():
        base = output / label / "original"
        prepare(example / "original", base, dt)
        for arm in ("original", "b5x", candidate):
            folder = output / label / arm
            if arm != "original":
                m = runs / arm / "model.pt"
                res = build(base, output / "request.json", m, folder)
                if (
                    res["inferences"] != 4
                    or res["molecules"] != 5
                    or not res["offline_multipoles"]
                ):
                    raise ValueError("Wrong profile")
                out["models"][arm] = sha(m)
                np.testing.assert_array_equal(
                    np.loadtxt(folder / "charges.tsv", skiprows=1, usecols=(0, 2)),
                    np.loadtxt(
                        example.parent.parent / arm / "mixture" / "package" / "charges.tsv",
                        skiprows=1,
                        usecols=(0, 2),
                    ),
                )
            env = dict(PATH="/usr/bin:/bin", HOME=str(folder), OMP_NUM_THREADS="1")
            if library_path:
                env["LD_LIBRARY_PATH"] = library_path
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                for name in (
                    "system.data",
                    "system.in",
                    "system.in.settings",
                    "system.in.init",
                ):
                    (work / name).write_bytes((folder / name).read_bytes())
                run_proc = subprocess.run(
                    [lmp, "-in", "system.in", "-screen", "none"],
                    cwd=work,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=180,
                )
                if run_proc.returncode:
                    raise ValueError(
                        (run_proc.stderr + (work / "log.lammps").read_text())[-1200:]
                    )
                result, first = assess(work, dt)
            if start is None:
                start = first
            np.testing.assert_array_equal(first, start)
            out["results"].setdefault(arm, {})[label] = result
            print(label, arm, result["max_abs_drift"], result["final_drift"], flush=True)
    for record in out["results"].values():
        drift = record["coarse"]["max_abs_drift"]
        record["ratio"] = record["fine"]["max_abs_drift"] / drift
        record["pass"] = drift <= 0.05 and record["ratio"] <= 0.5
    out["passed"] = all(r["pass"] for r in out["results"].values())
    save_json(out, output / "checks.json")
    if not out["passed"]:
        raise ValueError("Energy conservation gate missed")
    print(json.dumps({k: r["ratio"] for k, r in out["results"].items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("examples", "runs", "output", "lmp"):
        p.add_argument(field, type=Path)
    p.add_argument("--library-path")
    p.add_argument("--candidate", choices=("b6", "b5all"), default="b6")
    args = p.parse_args()
    torch.set_num_threads(1)
    run(
        args.examples.absolute() / "b5x/mixture",
        args.runs,
        args.output,
        args.lmp.absolute(),
        args.library_path,
        candidate=args.candidate,
    )
