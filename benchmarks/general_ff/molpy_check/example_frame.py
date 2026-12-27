"""Bind a chosen exported table and run one native MolPy step on the R1 example."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
from bind_frame import with_r1_charges


def native_step(frame, settings):
    ff = mp.io.lammps.LammpsForcefieldReader().read(settings)
    pairs = {s.name: s for s in ff.get_styles("pair")}
    pairs["lj/cut"].set(shift=1.0)
    pairs["coul/long/pme"].set(
        alpha=0.32, grid_x=80, grid_y=80, grid_z=80, order=6, dielectric=1.0000346111527092
    )
    terms = mp.ff.PotentialCompiler(ff).compile_typed(frame)
    md = mp.md.MD(units="real")
    md.set_timestep(0.25)
    md.set_neighbor(mp.core.NeighborList(12.0), skin=2.0)
    md.set_integrator(mp.md.VelocityVerlet())
    md.set_evaluator(terms)
    md.run(frame, 1)
    if md.step != 1:
        raise ValueError("Unexpected final timestep")
    cols = ("id", "mol_id", "type_id", "charge", "x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz")
    return np.column_stack([frame["atoms"][k] for k in cols])


def example(root, mode):
    import json

    frame = mp.io.read_lammps_data(root / "inputs/system.data", atom_style="full")
    types = json.loads((root / "inputs/box-types.json").read_text())
    charged = with_r1_charges(frame, root / "tables" / mode, type_elements=types)
    result = native_step(charged, root / "inputs/system.in.settings")
    reference = np.load(root / "reference" / (mode + ".npy"), allow_pickle=False)
    np.testing.assert_array_equal(result[:, :4], reference[:, :4])
    np.testing.assert_allclose(result[:, 4:], reference[:, 4:], atol=1.0e-8, rtol=1.0e-10)
    print(mode, len(result), "atoms, after 1 step, energy (kcal/mol)", charged.meta["energy"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("effective", "point"))
    example(**vars(p.parse_args()))
