"""Run the supplied flexible R1 system with MolPy's native MD.

python run_inside_molpy.py inputs results --steps 64
The dynamics and all force terms run inside MolPy. No external binary is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import molpy as mp
import numpy as np

INPUT = {
    "system.data": "cdcaf93bdfa76672e071ba9a0cb28f53789ccaf0e8f93e9f9d6f036360108160",
    "system.in.settings": "58329bfb5e3fc0dc561e4ae6e22d3168a06c8e55e6f902a379c482b3d2e88ea6",
}
COLUMNS = ("id", "mol_id", "type_id", "charge", "x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz")


def setup(src):
    for name, expected in INPUT.items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected input {name}")
    frame = mp.io.read_lammps_data(src / "system.data", atom_style="full")
    ff = mp.io.lammps.LammpsForcefieldReader().read(src / "system.in.settings")
    styles = {s.name: s for s in ff.get_styles("pair")}
    lj, es = styles["lj/cut"], styles["coul/long/pme"]
    if (
        ff.units != "real"
        or lj.params != {"mixing": "arithmetic", "cutoff": 10.0}
        or es.params != {"coulomb": 332.06371, "cutoff": 10.0}
        or tuple(map(list, ff.special_bonds)) != ([0.0, 0.0, 0.5], [0.0, 0.0, 5.0 / 6.0])
    ):
        raise ValueError("Mixing, cutoffs or units changed")
    # Run-level settings are outside system.in.settings.
    lj.set(shift=1.0)
    es.set(alpha=0.32, grid_x=80, grid_y=80, grid_z=80, order=6, dielectric=1.0000346111527092)
    terms = mp.ff.PotentialCompiler(ff).compile_typed(frame)
    if len(terms) != 6:
        raise ValueError("Incomplete GAFF2 terms")
    md = mp.md.MD(units="real")
    md.set_timestep(0.25)
    md.set_integrator(mp.md.VelocityVerlet())
    md.set_neighbor(mp.core.NeighborList(12.0), skin=2.0)
    md.set_evaluator(terms)
    return frame, md


def run(src, out, steps):
    if steps not in (0, 1, 64):
        raise ValueError("This comparison uses 0, 1 or 64 steps")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    frame, md = setup(src)
    identity = np.column_stack([frame["atoms"][name] for name in COLUMNS[:4]])
    ready = time.perf_counter()
    md.run(frame, steps)
    done = time.perf_counter()
    data = np.column_stack([frame["atoms"][name] for name in COLUMNS])
    np.testing.assert_array_equal(data[:, :4], identity)
    if data.shape != (7800, 13) or not np.isfinite(data).all() or md.step != steps:
        raise ValueError("Incomplete snapshot")
    # MolPy evaluates only potential energy and forces when run for zero steps.
    # In real units the LAMMPS conversion from mass * (angstrom/fs)^2 is 48.88821291^2.
    kinetic = 0.5 * 48.88821291**2 * np.dot(frame["atoms"]["mass"], (data[:, 7:10] ** 2).sum(1))
    if steps:
        np.testing.assert_allclose(frame.meta["kinetic"], kinetic, rtol=1e-11, atol=1e-10)
    summary = dict(
        engine="molpy.md.MD",
        molpy=mp.__version__,
        atoms=len(data),
        steps=steps,
        timestep_fs=md.timestep,
        inputs=INPUT,
        columns=COLUMNS,
        potential=float(frame.meta["energy"]),
        kinetic=float(frame.meta["kinetic"] if steps else kinetic),
        kinetic_source="molpy" if steps else "initial velocities",
        setup_s=ready - start,
        run_s=done - ready,
    )
    np.save(out / "state.npy", data, allow_pickle=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, choices=(0, 1, 64), default=64)
    run(**vars(p.parse_args()))
