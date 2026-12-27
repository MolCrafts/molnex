"""Replicate the isolated 39-atom integration fixture and check all mapped copies."""

from __future__ import annotations

import argparse
import itertools
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_tables import frames
from packed import sha
from parameterize import build
from train import read_json, save_json

COUNTS = dict(atoms=39, bonds=34, angles=54, dihedrals=36, impropers=1)
OFFSETS = np.array(list(itertools.product(range(10), range(5), range(4)))) * 50


def replicate_frame(source):
    """Copy the native molecule blocks and renumber only identities local to a copy."""
    small = frames.numbered(source, COUNTS["atoms"])
    if (
        set(small.keys()) - (set(COUNTS) | {"pairs"})
        or any(section not in small or small[section].n_rows != n for section, n in COUNTS.items())
        or not np.array_equal(np.unique(small["atoms"]["mol_id"]), np.arange(1, 6))
        or any(k in small["atoms"] for k in frames.IMAGE + frames.VELOCITY)
    ):
        raise ValueError("Expected five stationary molecules and the full 39-atom topology")
    n = len(OFFSETS)
    large = small.replicate(n)
    a = large["atoms"]
    a["id"] = np.arange(1, n * COUNTS["atoms"] + 1, dtype=np.uint64)
    a["mol_id"] = a["mol_id"] + np.repeat(np.arange(n, dtype=np.uint64) * 5, COUNTS["atoms"])
    large.coords = large.coords + np.repeat(OFFSETS, COUNTS["atoms"], axis=0)
    large.box = mp.Box.ortho((OFFSETS.max(axis=0) + 40).tolist())
    return large


def replicate(raw):
    return frames.encode(replicate_frame(raw.encode()), amoeba=False).decode()


def read_frames(path, n):
    fields = ("id",) + frames.POSITION + frames.FORCE
    with mp.io.lammps.LammpsDumpReader(path) as dump:
        if len(dump) != 6:
            raise ValueError("Expected six trajectory frames")
        return np.stack([frames.dump_rows(f, fields, n, step=i)[:, 1:] for i, f in enumerate(dump)])


def simulate(deck, engine, atoms):
    """Replay the six frames from the engine inputs without modifying the deck."""
    with tempfile.TemporaryDirectory(prefix="molnex-scale-") as tmp:
        work = Path(tmp)
        for name in ("system.in", "system.in.init", "system.in.settings", "system.data"):
            shutil.copyfile(deck / name, work / name)
        subprocess.run(
            [engine, "-in", "system.in", "-screen", "none"],
            cwd=work,
            env=dict(
                HOME=tmp,
                PATH="/usr/bin:/bin",
                OMP_NUM_THREADS="1",
                LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""),
            ),
            check=True,
            timeout=180,
        )
        values = read_frames(work / "trajectory.dump", atoms)
        runs = mp.io.read_lammps_log(work / "log.lammps").runs
        if len(runs) != 2:
            raise ValueError("Expected the initial energy and a five-step run")
        energy = np.asarray(runs[1].thermo["PotEng"])
        if energy.shape != (6,) or not np.isfinite(energy).all():
            raise ValueError("Expected six finite energies")
        return values, energy


def compare(template, model, folder, engine):
    base = template / "original"
    source = folder / "original"
    source.mkdir(parents=True, exist_ok=False)
    reference = template / "project_body"
    (source / "system.data").write_text(replicate((base / "system.data").read_text()))
    for name in ("system.in", "system.in.init"):
        shutil.copyfile(base / name, source / name)
    settings = (base / "system.in.settings").read_text()
    if settings.count("1000.00000000000000000") != 2:
        raise ValueError("Unexpected cutoff")
    # All within-copy interactions are inside 25 Å. Other copies are > 25 Å away.
    (source / "system.in.settings").write_text(
        settings.replace("1000.00000000000000000", "25.00000000000000000")
    )
    request = folder / "templates.json"
    spec = read_json(template / "project_body.json")
    spec["templates"] = [
        dict(name=m["name"].split("-")[0], smiles=m["smiles"], reference_ids=m["ids"])
        for m in spec.pop("components")[:4]
    ]
    save_json(spec, request)
    out = folder / "package"
    start = time.perf_counter()
    report = build(source, request, model, out)
    elapsed = time.perf_counter() - start
    if (report["molecules"], report["inferences"]) != (1000, 4):
        raise ValueError(report)
    q = mp.io.read_lammps_data(out / "system.data", atom_style="full")["atoms"]["charge"]
    direct = mp.io.read_lammps_data(reference / "system.data", atom_style="full")["atoms"]["charge"]
    err = float(np.max(np.abs(q.reshape(-1, 39) - direct)))
    if err > 1e-10:
        raise ValueError("Wrong template reuse")
    small, small_energy = simulate(reference, engine, 39)
    large, large_energy = simulate(out, engine, 7800)
    delta = large.reshape(6, 200, 39, 6) - small[:, None]
    delta[:, :, :, :3] -= OFFSETS[None, :, None, :]

    energy_error = float(np.abs(large_energy / 200 - small_energy).max())
    pos_error = float(np.max(np.abs(delta[:, :, :, :3])))
    force_error = float(np.max(np.abs(delta[:, :, :, 3:])))
    if not max(pos_error, force_error, energy_error) < 1e-8:
        raise ValueError((pos_error, force_error, energy_error))
    checks = dict(
        atoms=7800,
        molecules=1000,
        templates=4,
        frames=6,
        isolated_copies=200,
        spacing_A=50,
        cutoff_A=25,
        net=report["net"],
        charge_error=err,
        coordinate_error_A=pos_error,
        force_max_error=force_error,
        energy_error_per_copy=energy_error,
        preparation_seconds=elapsed,
        model=sha(model),
        engine=sha(engine),
    )
    save_json(checks, folder / "checks.json")
    print(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for item in ("template", "model", "folder", "engine"):
        parser.add_argument(item, type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    compare(a.template.resolve(), a.model, a.folder.resolve(), a.engine.resolve())
