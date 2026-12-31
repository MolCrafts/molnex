"""Repack the 1,000-molecule GAFF2 fixture as a single interacting periodic system."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_tables import frames
from packed import sha
from train import read_json, save_json

BOX = 44.0
COPIES = 200
COUNT = COPIES * 39
MIN_CONTACT = 2.0
SEED = 137


def atoms(text, n):
    return frames.sites(frames.numbered(text.encode(), n))


def align(x, packed):
    """Check a proper rigid fit in the primary image of the first atom."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(packed, dtype=np.float64)
    if (
        x.shape != y.shape
        or x.ndim != 2
        or x.shape[1] != 3
        or not x.size
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError("Invalid molecular coordinates")
    offsets = mp.Box.cube(BOX).delta(np.repeat(y[:1], len(y), axis=0), y, minimum_image=True)
    target = y[0] + offsets
    fit = mp.op.superpose(x, target)
    result = x @ fit.rotation.T + fit.translation
    diff = float(np.linalg.norm(result - target, axis=1).max())
    if not np.isfinite(diff) or diff > 0.002:
        raise ValueError(f"Atom order or geometry changed by {diff} A")
    return result, diff


def pack(data):
    from scale_check import replicate_frame

    frame = replicate_frame(data)
    frame.box = mp.Box.cube(BOX)
    source = frame.coords[:39]
    groups = frame["atoms"]["mol_id"][:39]
    xyz = mp.builder.RigidPacker(MIN_CONTACT, seed=SEED).pack(frame)
    copies = xyz.reshape(COPIES, 39, 3)
    worst = 0.0
    for molecule in range(1, 6):
        select = groups == molecule
        template = source[select]
        for copy in copies:
            _, error = align(template, copy[select])
            worst = max(worst, error)
    if worst > 1e-10:
        raise ValueError("Nonrigid packed molecule")
    frame.coords = xyz
    return frame, worst


def replace_xyz(data, xyz):
    return frames.relocate(data.encode(), xyz, box=mp.Box.cube(BOX)).decode()


def closest(frame):
    """Verify the required gap in the final, serialized periodic cell."""
    pairs = mp.core.NeighborList(3.0)
    pairs.build(frame.coords, frame.box)
    contacts = pairs.neighbors(dist_sq=True, disp=False)
    groups = frame["atoms"]["mol_id"]
    distinct = groups[contacts.query_point_indices()] != groups[contacts.point_indices()]
    if not np.any(distinct):
        raise ValueError("No intermolecular contacts below 3 Å")
    minimum = float(np.sqrt(contacts.dist_sq()[distinct].min()))
    if not np.isfinite(minimum) or minimum < MIN_CONTACT:
        raise ValueError("Initial clash across periodic boundaries")
    return minimum


def prepare_box(example, output):
    from periodic_md import prepare
    from scale_check import OFFSETS

    if len(OFFSETS) != COPIES:
        raise ValueError("Expected 200 copies of the isolated fixture")
    output.mkdir(parents=True, exist_ok=False)
    base = output / "original"
    prepare(example / "original", base, 0.2)
    small = (base / "system.data").read_bytes()
    cfg = read_json(example / "templates.json")
    cfg.update(
        interactions=["electrostatics"],
        electrostatics=dict(permanent_rank=0, polarization=False, penetration=False),
    )
    save_json(cfg, output / "templates.json")
    packed, error = pack(small)
    box = frames.encode(packed, amoeba=False)
    frame = frames.numbered(box, COUNT)
    sites = frame["atoms"]
    net = float(sites["charge"].sum())
    if abs(net) > 1e-9 or not np.array_equal(
        np.unique(sites["mol_id"]), np.arange(1, 5 * COPIES + 1)
    ):
        raise ValueError("Unexpected charge or molecule count")
    distance = closest(frame)
    if not np.isfinite(sites["mass"]).all() or np.min(sites["mass"]) <= 0:
        raise ValueError("Missing or invalid atomic masses")
    density = sites["mass"].sum() * 1e24 / (6.02214076e23 * frame.box.volume())
    (base / "system.data").write_bytes(box)
    init = base / "system.in.init"
    init.write_text(init.read_text().replace("2.0 nsq", "2.0 bin"))
    settings = base / "system.in.settings"
    settings.write_text(
        settings.read_text().replace("lj/cut/coul/long 12", "lj/cut/coul/long 10")
    )
    entry = base / "system.in"
    header = entry.read_text().split("kspace_style")[0]
    entry.write_text(
        header + "kspace_style ewald 1e-7\nthermo_style custom step atoms pe ecoul elong\n"
        "thermo_modify norm no format float %.17g\nrun 0\n"
    )
    result = dict(
        molecules=5 * COPIES,
        atoms=COUNT,
        length_A=BOX,
        density_g_cm3=float(density),
        min_contact_A=distance,
        max_fit_change_A=error,
        packer="molpy.builder.RigidPacker",
        minimum_required_A=MIN_CONTACT,
        system_sha256=sha(base / "system.data"),
        net=net,
        seed=SEED,
    )
    save_json(result, output / "packing.json")
    print(result)


def export(root, folder, arm):
    from parameterize import build

    dest = folder / arm
    model = root / "runs" / arm / "model.pt"
    report = build(folder / "original", folder / "templates.json", model, dest)
    if (report["molecules"], report["inferences"]) != (COPIES * 5, 4):
        raise ValueError("Template miss")
    q = atoms((dest / "system.data").read_text(), COUNT)[:, 3].reshape(COPIES, 39)
    ref = atoms((root / "examples" / arm / "mixture/package/system.data").read_text(), 39)[:, 3]
    err = float(np.max(np.abs(q - ref)))
    if err > 1e-9 or abs(q.sum()) > 1e-9:
        raise ValueError("Charge or rigid-invariance error")
    result = dict(
        mode=report["mode"],
        max_delta_q=err,
        net=float(q.sum()),
        count=report["inferences"],
        model_sha256=sha(model),
    )
    save_json(result, dest / "reuse.json")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--arm", choices=["b5x", "b5all"])
    args = p.parse_args()
    torch.set_num_threads(1)
    if not (args.prepare or args.arm):
        p.error("select --prepare or --arm")
    if args.prepare:
        prepare_box(args.root / "examples/b5x/mixture", args.folder)
    if args.arm:
        export(args.root, args.folder, args.arm)
