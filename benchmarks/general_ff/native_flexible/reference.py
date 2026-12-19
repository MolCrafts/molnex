"""Independent static checks using the original graph axes, explicit Ewald and host bonded terms."""

from __future__ import annotations

import math

import molpy as mp
import numpy as np
import torch

from liquid_check.system import MVV2E
from native_flexible import axes_native
from native_rank import frames as rigid
from native_rank.validation import peak
from nonbonded.pair_export import MASS
from rank_box import reader, reference


def frames(work, deck, params):
    elapsed = reader.statuses((work / "log.lammps").read_text(), deck)
    log = mp.io.read_lammps_log(work / "log.lammps")
    (run,) = log.runs
    thermo = run.thermo
    cols = (
        "Step PotEng E_coul E_vdwl E_mol KinEng TotEng c_parts[4] c_parts[5] E_bond E_angle".split()
    )
    if thermo.columns != cols or log.warnings:
        raise ValueError("Unexpected thermo output")
    t = thermo.rows
    steps = np.arange(0, deck["steps"] + 1, deck["save_every"])
    np.testing.assert_array_equal(steps, t[:, 0])
    for a, b in ((1, (2, 3, 4)), (2, (7, 8)), (6, (1, 5)), (4, (9, 10))):
        np.testing.assert_allclose(t[:, a], t[:, b].sum(1), atol=1e-9, rtol=0)
    if not params["polarization"]:
        np.testing.assert_array_equal(t[:, 8], 0.0)
    ids = []
    for inst in params["instances"]:
        if inst["start_id"] != len(ids) + 1:
            raise ValueError("Molecule order")
        template = params["templates"][inst["name"]]
        for typ, q in zip(template["type_id"], template["q"], strict=True):
            ids.append((len(ids) + 1, inst["molecule"], typ, q))
    keys = ["id", "mol_id", "type_id", "charge", "xu", "yu", "zu", "fx", "fy", "fz"]
    z = []
    box = params["box_A"]
    with mp.io.lammps.LammpsDumpReader(work / "frames.dump") as records:
        for step, f in zip(steps, records, strict=True):
            if f.meta["timestep"] != step or f["atoms"].keys() != keys:
                raise ValueError("Wrong atom columns or timesteps")
            np.testing.assert_array_equal(f.box.matrix, np.eye(3) * box)
            np.testing.assert_array_equal(f.box.origin, np.zeros(3))
            v = np.column_stack([f["atoms"][k] for k in keys])
            np.testing.assert_allclose(v[:, :4], ids, atol=1e-11, rtol=0.0)
            z.append(v[:, 4:])
    z = np.array(z)
    if (
        z.shape != (len(t), deck["atoms"], 6)
        or not np.isfinite(z).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Incomplete atom dump")
    return z[:, :, :3].copy(), z[:, :, 3:].copy(), t, elapsed


def energy(params, x):
    bond = x.new_zeros(())
    angle = x.new_zeros(())
    lengths, angles = [], []
    for inst in params["instances"]:
        row = params["harmonic"][inst["name"]]
        y = x[inst["start_id"] - 1 :]
        for i, j, k, r0 in row["bonds"]:
            r = torch.linalg.vector_norm(y[i - 1] - y[j - 1])
            lengths.append(r)
            bond = bond + k * (r - r0).square()
        for i, j, l, k, a0 in row["angles"]:
            a = y[i - 1] - y[j - 1]
            b = y[l - 1] - y[j - 1]
            theta = torch.atan2(torch.linalg.vector_norm(torch.linalg.cross(a, b)), a @ b)
            angles.append(theta)
            angle = angle + k * (theta - math.radians(a0)).square()
    return torch.stack([bond, angle]), torch.stack(lengths), torch.stack(angles)


def internal(params, x, *, grad=True):
    y = torch.tensor(x, dtype=torch.double, requires_grad=grad)
    e, r, a = energy(params, y)
    f = -torch.autograd.grad(e.sum(), y)[0].numpy() if grad else None
    return e.detach().numpy(), f, r.detach().numpy(), np.rad2deg(a.detach().numpy())


def values(params, x, split=0.36, *, grad=True):
    e, g, checks = reference.values(params, x, split, original=True, grad=grad)
    b, h, r, a = internal(params, x, grad=grad)
    return np.r_[e, b], g + h if grad else None, checks, r, a


def derivative(params, x, e, g):
    alt, force, *_ = values(params, x, split=0.415)
    v = np.cos(np.arange(x.size).reshape(x.shape) * 1.973 + 0.47)
    v /= np.linalg.norm(v)
    step = 1.0e-4
    a, b, c, d = [values(params, x + i * step * v, grad=False)[0].sum() for i in (-2, -1, 1, 2)]
    return dict(
        split_energy=peak(e - alt),
        split_force=peak(g - force),
        projection=peak((v * g).sum() + (a - 8 * b + 8 * c - d) / (12 * step)),
    )


def axes_error(params, x):
    err = np.zeros(2)
    for group in params["instances"]:
        row = params["templates"][group["name"]]
        start = group["start_id"] - 1
        xyz = x[:, start : start + len(row["z"])]
        err = np.maximum(err, axes_native.errors(row, xyz))
    return err


def kinetic(params, v):
    mass = np.asarray(
        [MASS[z] for p in params["instances"] for z in params["templates"][p["name"]]["z"]]
    )
    return float(0.5 * MVV2E * (mass @ np.square(v).sum(axis=1)))


def legacy(params, x):
    # Negative control only. Reuse one rigid projection on the first occurrence.
    raw = {}
    for row in params["instances"]:
        name = row["name"]
        if name in raw:
            continue
        t = params["templates"][name]
        start = row["start_id"] - 1
        old = rigid.project(t, x[0, start : start + len(t["z"])])
        raw[name] = dict(t, frames=old)
    wrong = dict(params, templates=raw)
    e, g, _ = reference.values(wrong, x[0])
    u, h, _ = reference.values(params, x[0], original=True)
    return dict(nonbonded_energy=peak(e - u), site=peak(g - h))
