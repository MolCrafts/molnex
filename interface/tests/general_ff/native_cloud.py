"""Check native periodic point charges, split types and an optional finite-range table."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from bulk_md import N, digest, evaluate_dynamics, input_rows, programs, series
from native_tables import frames

FIELDS = "Step Atoms PotEng E_vdwl E_coul E_long E_bond E_angle E_dihed E_impro".split()
STYLES = ("ewald", "pppm")


def script(folder, mode):
    common, sep, _ = (folder / "system.in").read_text().partition("kspace_style ewald 1e-7")
    if not sep:
        raise ValueError("Expected the Ewald single-point example")
    if mode == "dynamics":
        return programs(folder)["in.dynamics"]
    if mode != "static":
        raise ValueError("Unknown validation mode")
    text = (
        common
        + """fix hold all nve
thermo_style custom step atoms pe evdwl ecoul elong ebond eangle edihed eimp
thermo_modify norm no lost error format float %.17g
"""
    )
    for style in STYLES:
        text += f"""kspace_style {style} 1e-7
run 0
write_dump all custom {style}.dump id mol type q x y z fx fy fz modify sort id format float %.17g
"""
    return text


def static(work, log, atoms, dest):
    groups = series(log, FIELDS)
    if len(groups) != 2 or any(v.shape != (1, len(FIELDS)) for v in groups):
        raise ValueError("Missing energy components")
    result = {}
    f = {}
    for style, obs in zip(STYLES, groups, strict=True):
        path = work / f"{style}.dump"
        box = mp.Box.cube(44.0)
        data = frames.single_dump(path, frames.SITES + frames.FORCE, N, box=box)
        if data.shape != (N, 10) or not np.isfinite(data).all() or obs[0, 1] != N:
            raise ValueError("Changed atom count, force, position or type")
        np.testing.assert_allclose(data[:, :4], atoms[:, :4], rtol=0, atol=1e-12)
        delta = box.delta(atoms[:, 4:7], data[:, 4:7], minimum_image=True)
        np.testing.assert_allclose(delta, 0, rtol=0, atol=1e-12)
        f[style] = data[:, 7:]
        result[style] = dict(zip(FIELDS, obs[0].tolist(), strict=True))
        if abs(obs[0, 2] - sum(obs[0, 3:])) > 1e-5:
            raise ValueError("Unexpected energy terms")
    delta = f["ewald"] - f["pppm"]
    rms = float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))
    gap = float((groups[1][0, 2] - groups[0][0, 2]) / N)
    if abs(gap) >= 1e-4 or rms >= 2e-4:
        raise ValueError(("Long-range settings", gap, rms))
    out = dest / "forces.npz"
    np.savez_compressed(out, **f)
    return dict(
        energy=result,
        delta_per_atom=gap,
        force_rms=rms,
        force_max=float(np.linalg.norm(delta, axis=1).max()),
        forces=digest(out),
    )


def stage(folder, work):
    meta = json.loads((folder / "manifest.json").read_bytes())
    expected = {"system.in.init", "system.in.settings", "system.in", "system.data"}
    files = meta["engine_files"]
    if (
        meta["templates"] != 4
        or meta["molecules"] != 1000
        or meta["atoms"] != N
        or not expected <= set(files)
        or set(files) - expected
        and not meta["penetration"]
    ):
        raise ValueError("Incorrect system or dependencies")
    if meta["penetration"] and len(files) != len(expected) + meta["cross_terms"]:
        raise ValueError("Missing pair tables")
    for f, h in files.items():
        if f not in expected and not re.fullmatch(r"tables/[1-9][0-9]*-[1-9][0-9]*\.table", f):
            raise ValueError("Unexpected dependency")
        if digest(folder / f) != h:
            raise ValueError(f"Changed native input {f}")
        (work / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / f, work / f)
    return meta


def execute(work, engine, libs, deck, dest):
    env = dict(PATH="/usr/bin:/bin", HOME=str(work), OMP_NUM_THREADS="1")
    if libs:
        env["LD_LIBRARY_PATH"] = libs
    p = subprocess.run(
        [engine, "-in", deck, "-screen", "none"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=5400,
    )
    path = work / "log.lammps"
    text = path.read_text() if path.exists() else ""
    (dest / (deck + ".log")).write_text(text)
    if (
        p.returncode
        or not text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
        or "ERROR:" in text
        or "WARNING:" in text
    ):
        lines = [t for t in text.splitlines() if "WARNING:" in t or "ERROR:" in t]
        raise ValueError((lines[:4], (text + p.stderr)[-650:]))
    return text


def run(folder, engine, libs, dest, mode):
    atoms = input_rows(folder)
    data = script(folder, mode)
    file = "in." + mode
    source = folder / file
    if source.exists() and source.read_text() != data:
        raise ValueError("Mismatched validation script")
    source.write_text(data)
    dest.mkdir(parents=True)
    result = dict(
        files=digest(folder / "manifest.json"), engine=digest(engine), script=digest(source)
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage(folder, work)
        shutil.copyfile(source, work / file)
        try:
            log = execute(work, engine, libs, file, dest)
        finally:
            trajectory = work / "trajectory.dump"
            if mode == "dynamics" and trajectory.is_file():
                shutil.copyfile(trajectory, dest / trajectory.name)
        if mode == "static":
            result[mode] = static(work, log, atoms, dest)
        else:
            result[mode] = evaluate_dynamics(work, log, atoms)
            result["trajectory"] = digest(trajectory)
    (dest / "checks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result[mode].items() if k not in ("nvt", "nve")}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["static", "dynamics"])
    for k in ("folder", "engine", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--library-path", default="")
    opts = p.parse_args()
    run(opts.folder, opts.engine.resolve(), opts.library_path, opts.dest, opts.mode)
