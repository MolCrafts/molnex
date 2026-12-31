"""Derive 729-water LAMMPS controls from frozen single-graph table exports."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from liquid_check import system
from native_rank import selection
from native_release import export as molecular
from native_tables import frames
from nonbonded.identity import digest, read, save
from polar_liquid import cells, validation
from rank_box import export

SPEC = "4a8e9db8025924bf9197b7606d60c5d577ecd475ef5859fc8abbad37ad94332b"
PROOF = "621fb26b0bf35b4addc85319940506af8594d9bd4350bc9a5023fbf254a5d88b"
MODES = ("r0-S", "r0-P", "r1-S", "r1-P", "r2-S", "r2-P")
PROBES = ("base", "shiftlo", "shifthi", "turnlo", "turnhi")
AXIS = np.array([2.0, -3.0, 5.0]) / np.sqrt(38.0)
STEP = 1.0e-4
STEPS = 64
SAVE = 16
WATER = "[O:1]([H:2])[H:3]"


def inputs(source):
    p = source / "records/geometry.npz"
    if digest(p) != validation.GEOMETRY:
        raise ValueError("Need frozen geometry")
    with np.load(p) as f:
        x = f["warm"]
    if x.shape != (729, 3, 3) or not np.isfinite(x).all():
        raise ValueError("Unexpected water box")
    return x


def series(kind):
    if kind == "pilot":
        for m in MODES:
            for shift in PROBES:
                yield m, shift, None
    elif kind == "time":
        for i, seed in enumerate(system.SEEDS):
            for m in MODES[2 * i :] + MODES[: 2 * i]:
                yield m, "base", seed
    else:
        raise ValueError("Unexpected experiment")


def coordinates(x, key):
    if key not in PROBES:
        raise ValueError(key)
    y = x.copy()
    sign = 1 if key.endswith("hi") else -1
    if key.startswith("shift"):
        y[0] = mp.op.transform_points(y[0], np.eye(3), sign * STEP * AXIS)
    elif key.startswith("turn"):
        relative, center = mp.op.center_points(y[0])
        y[0] = mp.op.transform_points(relative, mp.op.axis_angle(AXIS, sign * STEP), center)
    return y


def sample(x, mode):
    if mode not in MODES:
        raise ValueError(mode)
    template = dict(name="water", smiles=WATER, copies=x.tolist())
    common = dict(steps=STEPS, save_every=SAVE, templates=[template], box_A=system.BOX)
    if mode == "r0-S":
        return dict(common, mode="static", solver="pppm", method="molecular")
    return dict(
        common,
        permanent_rank=int(mode[1]),
        penetration=True,
        polarization=mode.endswith("P"),
        short_range="27A",
    )


def compile_tables(weights, folder, x):
    baseline = {}
    common = None
    hashes = {}
    for mode in MODES:
        path = folder / mode
        req = sample(x, mode)
        if mode == "r0-S":
            info = molecular.execute(weights, req, "27A", path)
        else:
            info = export.execute(weights, req, path)
        deck = read(path / "deck.json", info["deck"])
        params = read(path / "parameters.json", deck["parameters"])
        if (
            info.get("signed", info.get("short_range")) != selection.READOUT
            or info["graphs"] != 1
            or info["copies"] != system.N
            or deck["atoms"] != system.N * 3
            or info["graph_calls_per_step"]
            or deck["network_calls_per_step"]
            or deck["steps"] != STEPS
            or params["polarization"] != mode.endswith("P")
        ):
            raise ValueError(("Incompatible inputs", mode))
        t = params["templates"]["water"]
        meta = {k: t[k] for k in ("q", "core", "grid", "z", "smiles")}
        terms = {k: t[k] for k in ("abcd", "blocks", "category")}
        common = meta if common is None else common
        if common != meta or terms != baseline.setdefault(mode[-1], terms):
            raise ValueError(("Different charge or short-range parameters", mode))
        hashes[mode] = digest(path / "inference.json")
        print(mode, info["graphs"], info["copies"], deck["atoms"], flush=True)
    return hashes


def variant(src, path, stamp, x, key, seed):
    info = read(src / "inference.json", stamp)
    deck = read(src / "deck.json", info["deck"])
    cfg = (src / "system.in").read_text()
    header, old = cfg.split("\nneighbor ")
    old = old.split("\n", 1)[1]
    old = old.split("\ntimestep ")[0]
    compute = "compute parts all pair amoeba" if deck["solver"] == "amoeba-pme" else ""
    if compute and compute not in old:
        raise ValueError("Missing AMOEBA energy details")
    steps = STEPS if seed else 0
    fix = "bodies all rigid/nve molecule" if steps else "evaluate all nve"
    parts = " c_parts[4] c_parts[5]" if compute else ""
    program = (
        header
        + f"""
neighbor 1.2 bin
neigh_modify every 1 delay 0 check yes
{compute}
timestep 0.1
fix {fix}
thermo {SAVE if steps else 1}
thermo_style custom step pe ke etotal temp ecoul evdwl elong{parts}
thermo_modify norm no lost error format float %.17g
dump audit all custom {SAVE if steps else 1} frames.dump id mol type q xu yu zu fx fy fz
dump_modify audit sort id format float %.17g
run {steps}
"""
        + ("" if steps else "unfix evaluate\n")
    )
    amoeba = bool(compute)
    frame = frames.water_frame(src / "system.data", system.N, system.BOX, amoeba=amoeba)
    # A periodic writer may translate a whole copy by an integer lattice vector.
    delta = frame.coords.reshape(x.shape) - x
    centered = mp.Box.ortho([system.BOX] * 3, origin=[-system.BOX / 2] * 3)
    residual, images = centered.wrap(delta.reshape(-1, 3))
    images = images.reshape(delta.shape)
    np.testing.assert_allclose(residual, 0.0, rtol=0.0, atol=1.0e-11)
    if np.any(images != images[:, :1]):
        raise ValueError("Split water body")
    moved = frame.coords.reshape(x.shape).copy()
    moved[0] = coordinates(x, key)[0] + delta[0]
    if seed:
        frames.set_velocity(frame, system.rigid_velocity(x, seed).reshape(-1, 3))
    data = frames.move_water(frame, moved, system.BOX)
    path.mkdir()
    (path / "system.in").write_text(program)
    (path / "system.data").write_bytes(data)
    for name, h in deck["files"].items():
        if digest(src / name) != h:
            raise ValueError("Changed input")
        if name not in ("system.in", "system.data"):
            (path / name).write_bytes((src / name).read_bytes())
    return dict(
        source=stamp,
        mode=src.name,
        shift=key,
        seed=seed,
        steps=steps,
        files={k: digest(path / k) for k in deck["files"]},
        network_calls_per_step=0,
    )


def build(a):
    torch.set_num_threads(1)
    if (
        digest(a.root / "evidence/spec.md") != SPEC
        or digest(a.cells / "evidence/confirm1.json") != PROOF
        or not a.tag.isalnum()
    ):
        raise ValueError("Different protocol")
    path = a.dest / a.tag
    path.mkdir()
    x = inputs(a.source)
    base = path / "base"
    base.mkdir()
    hashes = compile_tables(a.weights, base, x)
    stages = {}
    for kind in ("pilot", "time"):
        cases = []
        for m, key, seed in series(kind):
            tag = m + "-" + str(seed or key)
            data = variant(base / m, path / tag, hashes[m], x, key, seed)
            cases.append(dict(data, tag=tag))
        stages[kind] = cases
    print(
        save(
            path / "index.json",
            dict(
                spec=SPEC,
                proof=PROOF,
                geometry=validation.GEOMETRY,
                base=hashes,
                code={
                    m.__name__: digest(Path(m.__file__))
                    for m in (system, export, molecular, selection, cells)
                },
                program=digest(Path(__file__)),
                stages=stages,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "cells", "weights", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("tag")
    build(p.parse_args())
