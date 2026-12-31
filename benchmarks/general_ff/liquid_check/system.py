"""Make matched, rigid, neutral, single-component liquid inputs from experiment 33."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import molpy as mp
import numpy as np

from native_tables import frames
from native_tables.periodic import frame
from nonbonded.identity import digest, read, save

SPEC = "34fb33bbbe2f3e256bf07954c09886e858099070ce16248d240837e4f017b60e"
AMENDMENT = "e1173cc1ecea702b88a38be023c5da9b543cb6d39548aed54dc0fd4e80bc4a47"
SOURCE = "f15ac4ba4db69c5e011aa969435cef991989e7ad0165f9ea73b07880a376d591"
MASS = np.array([15.999, 1.008, 1.008])[:, None]
N = 729
BOX = float((N * MASS.sum() * 1e-3 / 997.0 / 6.02214076e23 * 1e30) ** (1 / 3))
KB, MVV2E, NKTV2P = 0.0019872067, 48.88821291**2, 68568.415
T, DOF = 298.15, N * 6 - 3
SEEDS = (137, 1137, 2137)
MODELS = ("lj", "spline")
PILOT, BURN, LENGTH, BLOCK = 1024, 65536, 262144, 16384


def water_labels(n):
    """Mass and molecule ID in oxygen-first order."""
    return np.tile(MASS[:, 0], n), np.repeat(np.arange(1, n + 1, dtype=np.uint64), 3)


def center(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-2:] != (3, 3):
        raise ValueError("Expected intact water triplets")
    positions = np.ascontiguousarray(x.reshape(-1, 3))
    mass, groups = water_labels(len(positions) // 3)
    result = mp.compute.CenterOfMass().compute(
        positions=positions, masses=mass, partition=groups
    )
    return result.centers.reshape((*x.shape[:-2], 1, 3))


def wrap_water(x, box=BOX):
    """Bring centres of mass into the primary cell without splitting a molecule."""
    _, image = mp.Box.cube(box).wrap(center(x)[:, 0])
    return x - image[:, None, :] * box


def rigid_velocity(x, seed):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (3, 3):
        raise ValueError("Expected intact water molecules")
    mass, groups = water_labels(len(x))
    draw = mp.md.MaxwellBoltzmann(T, units="real", seed=seed, remove_com=True)
    v = draw.rigid_velocities(np.ascontiguousarray(x.reshape(-1, 3)), mass, groups)
    return v.reshape(x.shape)


def script(source, steps, real):
    if source.count("neighbor 0.55 bin") != 1:
        raise ValueError("Changed neighbor list")
    header = source.split("neighbor 0.55 bin")[0]
    if real:
        header += "kspace_modify compute no\n"
    integration = (
        "rigid/nvt molecule temp 298.15 298.15 100" if steps > 1 else "rigid/nve molecule"
    )
    every = 1 if steps == 1 else 4096
    fields = "v_pcom c_sumterm[1] c_sumterm[2]"
    tail = "restart 8192 restart.a restart.b\n" if steps == LENGTH else ""
    return (
        header
        + f"""neighbor 1.2 bin
neigh_modify delay 0 every 1 check yes
timestep {1e-5 if steps == 1 else 1.0}
fix bodies all {integration}
compute pbare all pressure NULL pair kspace
compute preal all pressure NULL pair
compute plr all pressure NULL kspace
compute molecules all chunk/atom molecule nchunk once ids once
compute mid all com/chunk molecules
compute vel all vcm/chunk molecules
compute ref all chunk/spread/atom molecules c_mid[1] c_mid[2] c_mid[3] c_vel[1] c_vel[2] c_vel[3]
compute u all property/atom xu yu zu
variable kin atom mass*(c_ref[4]^2+c_ref[5]^2+c_ref[6]^2)
variable offset atom (c_u[1]-c_ref[1])*fx+(c_u[2]-c_ref[2])*fy+(c_u[3]-c_ref[3])*fz
compute sumterm all reduce sum v_kin v_offset
variable pcom equal c_pbare+(c_sumterm[1]*{MVV2E:.17g}-c_sumterm[2])*{NKTV2P:.17g}/3.0/vol
thermo {1 if steps == 1 else 64}
thermo_style custom step temp ke pe etotal press vol c_pbare c_preal c_plr evdwl ecoul &
elong emol {fields}
thermo_modify norm no lost error flush yes format float %.17g
group oxygen type 1
dump oxy oxygen custom {1 if steps == 1 else 256} oxygen.dump id xu yu zu
dump_modify oxy sort id format float %.17g
dump audit all custom {every} frames.dump id mol type q xu yu zu vx vy vz fx fy fz
dump_modify audit sort id format float %.17g
{tail}run {steps}
"""
    )


def settings(short):
    if short:
        for tag, s in (("lo", 0.9999), ("mid", 1.0), ("hi", 1.0001), ("real", 1.0)):
            yield tag, 0, 0, s
        yield "first", 0, 1, 1.0
        yield "pilot", 137, PILOT, 1.0
    else:
        for seed in SEEDS:
            yield str(seed), seed, LENGTH, 1.0


def build(root, study):
    h = read(study / "records/decks.json", SOURCE)
    coords = study / "records/coordinates.npy"
    if digest(coords) != h["coords"] or digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Changed starting coordinates or spec")
    x = np.load(coords, allow_pickle=False)
    if x.shape != (N, 3, 3):
        raise ValueError("Shape")
    v = {s: rigid_velocity(x, s) for s in SEEDS}
    v[0] = np.zeros_like(x)
    np.savez(root / "records/start.npz", x=x, **{str(k): a for k, a in v.items()})
    cases = {}
    for name in MODELS:
        src = study / "decks/nve" / name
        data = read(src / "deck.json", h["index"]["nve"][name])
        p = read(src / "parameters.json", data["params"])
        t = p["templates"]["water"]
        if (
            t["z"] != [8, 1, 1]
            or t["type_id"] != [1, 2, 2]
            or p["box_A"] != 27.936
            or any(digest(src / k) != val for k, val in data["files"].items())
        ):
            raise ValueError("Invalid original input")
        for short in (True, False):
            for tag, seed, steps, scale in settings(short):
                key = name + "-" + tag
                dst = root / "decks" / key
                dst.mkdir(exist_ok=True, parents=True)
                box = BOX * scale
                xyz = x + center(x) * (box / p["box_A"] - 1)
                _, n = frame(
                    {"water": (None, xyz)}, p["templates"], {"water": t["type_id"]}, box, dst
                )
                if n != 3 * N:
                    raise ValueError("Shape")
                path = dst / "system.data"
                moving = frames.with_velocity(path, v[seed].reshape(-1, 3), amoeba=False)
                path.write_bytes(frames.encode(moving, amoeba=False))
                (dst / "system.in").write_text(
                    script((src / "system.in").read_text(), steps, tag == "real")
                )
                if "system.table" in data["files"]:
                    shutil.copyfile(src / "system.table", dst / "system.table")
                cases[key] = dict(
                    name=name,
                    seed=seed,
                    steps=steps,
                    box_A=box,
                    tag=tag,
                    q=t["q"],
                    files={k: digest(dst / k) for k in data["files"]},
                )
    payload = dict(
        spec=SPEC,
        pressure=AMENDMENT,
        source=SOURCE,
        code=digest(Path(__file__)),
        cases=cases,
        start=digest(root / "records/start.npz"),
    )
    print(BOX, save(root / "records/decks.json", payload))


def reference(root, stamp):
    h = read(root / "records/decks.json", stamp)
    if (
        not stamp
        or h["spec"] != SPEC
        or h["pressure"] != AMENDMENT
        or digest(root / "evidence/pressure.md") != AMENDMENT
        or h["source"] != SOURCE
        or digest(root / "evidence/acceptance.md") != SPEC
        or digest(Path(__file__)) != h["code"]
        or digest(root / "records/start.npz") != h["start"]
    ):
        raise ValueError("Changed configuration")
    for key, c in h["cases"].items():
        if any(digest(root / "decks" / key / k) != v for k, v in c["files"].items()):
            raise ValueError("Changed inputs")
    return h


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("study", type=Path)
    build(**vars(p.parse_args()))
