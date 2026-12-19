"""Prepare a common flexible R1 system for two native MD drivers."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import molpy as mp
import numpy as np

from native_tables import frames

SOURCE = {
    "system.data": "a0060d8cc3e9662f7d9229934533023a4086d51f8c407d4d40c9fb0947d5c0b1",
    "system.in.settings": "58329bfb5e3fc0dc561e4ae6e22d3168a06c8e55e6f902a379c482b3d2e88ea6",
    "trajectory.dump": "3069c91b5f0c54e0a4000493e1033981fa6a99b08094df64beabc7756fcc4770",
}
N = 7800
DECK = """units real
atom_style full
boundary p p p
neighbor 2.0 bin
read_data system.data
include system.in.settings
dielectric 1.0000346111527092
pair_modify shift yes table 0
kspace_style pppm 1.0e-6
kspace_modify mesh 80 80 80 order 6 gewald 0.32
neigh_modify every 1 delay 0 check yes
thermo 1
thermo_style custom step temp pe ke etotal ebond eangle edihed eimp evdwl ecoul elong
thermo_modify norm no lost error format float %.17g
timestep 0.25
dump sample all custom {stride} states.dump id mol type q x y z vx vy vz fx fy fz
dump_modify sample sort id format float %.17g
fix evolve all nve
run {steps}
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(data, xyz, image, velocity):
    f = mp.io.read_lammps_data(data.encode(), atom_style="full")
    a = f["atoms"]
    if (
        "bonds" not in f
        or not np.array_equal(a["id"], np.arange(1, N + 1))
        or any(key in a for key in frames.IMAGE)
    ):
        raise ValueError("Unexpected atom identity or image flag")
    pos = np.asarray(xyz, dtype=np.float64)
    flags = np.asarray(image)
    if (
        pos.shape != (N, 3)
        or not np.isfinite(pos).all()
        or flags.shape != pos.shape
        or flags.dtype.kind not in "iu"
        or np.any(flags < np.iinfo(np.int32).min)
        or np.any(flags > np.iinfo(np.int32).max)
    ):
        raise ValueError("Invalid coordinates or image flags")
    f.coords = np.ascontiguousarray(pos)
    a = f["atoms"]
    for key, col in zip(frames.IMAGE, flags.astype(np.int32).T, strict=True):
        a[key] = col
    frames.set_velocity(f, velocity)
    return frames.encode(f, amoeba=False).decode()


def last_positions(source, f):
    with mp.io.lammps.LammpsDumpReader(source) as reader:
        if not len(reader):
            raise ValueError("Missing final snapshot")
        last = reader[-1]
    a = last["atoms"]
    keys = ("id", "mol_id", "type_id", "charge")
    columns = ("xu", "yu", "zu")
    if (
        last.meta["timestep"] != 8000
        or set(a.keys()) != set(keys + columns)
        or len(a["id"]) != N
        or not np.all(last.box.pbc)
    ):
        raise ValueError("Missing final snapshot")
    for name in keys:
        np.testing.assert_array_equal(a[name], f["atoms"][name])
    np.testing.assert_array_equal(last.box.matrix, np.eye(3) * 44.0)
    np.testing.assert_array_equal(last.box.matrix, f.box.matrix)
    np.testing.assert_array_equal(last.box.origin, f.box.origin)
    original = np.column_stack([a[k] for k in columns]).astype(np.float64)
    if not np.isfinite(original).all():
        raise ValueError("Invalid unwrapped coordinates")
    xyz, image = f.box.wrap(original)
    np.testing.assert_allclose(f.box.unwrap(xyz, image), original, atol=1e-13, rtol=0)
    return xyz, image


def prepare(src, root):
    if {key: digest(src / key) for key in SOURCE} != SOURCE:
        raise ValueError("R1 source hashes differ")
    f = mp.io.read_lammps_data(src / "system.data", atom_style="full")
    atoms = f["atoms"]
    xyz, image = last_positions(src / "trajectory.dump", f)
    vel = np.asarray(
        mp.md.MaxwellBoltzmann(298.15, units="real", seed=137, remove_com=True).velocities(
            xyz, np.ascontiguousarray(atoms["mass"])
        )
    )
    if not np.isfinite(vel).all() or np.max(abs(vel.T @ atoms["mass"])) > 1e-9:
        raise ValueError("Invalid initial velocities")
    data = replace((src / "system.data").read_text(), xyz, image, vel)
    out = {}
    for steps in (1, 64):
        folder = root / str(steps)
        folder.mkdir()
        shutil.copyfile(src / "system.in.settings", folder / "system.in.settings")
        (folder / "system.data").write_text(data)
        (folder / "system.in").write_text(DECK.format(steps=steps, stride=steps))
        back = mp.io.read_lammps_data(folder / "system.data", atom_style="full")
        np.testing.assert_array_equal(back.coords, xyz)
        for k in ("atoms", "bonds", "angles", "dihedrals", "impropers"):
            for key in f[k].keys():
                if key not in ("x", "y", "z"):
                    np.testing.assert_array_equal(f[k][key], back[k][key])
        for i, key in enumerate(("vx", "vy", "vz")):
            np.testing.assert_array_equal(vel[:, i], back["atoms"][key])
        out[steps] = {path.name: digest(path) for path in sorted(folder.iterdir())}
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("root", type=Path)
    prepare(**vars(p.parse_args()))
