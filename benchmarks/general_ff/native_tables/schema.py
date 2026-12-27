"""Validate explicit mapped dimer or cubic rigid-body requests before loading tensors."""

from __future__ import annotations

import math
import re

import molpy as mp
import numpy as np

import chemistry
from chemistry import mapped_mol
from nonbonded.identity import parse
from nonbonded.pair_export import CUT, INNER, MASS, NAMES, validate


def integer(value, minimum):
    return type(value) is int and value >= minimum


def check_inertia(x, numbers):
    """Test the reset and subsequent consistency check in LAMMPS 22 Jul 2025."""
    if (np.linalg.matrix_rank(mp.op.center_points(x)[0], tol=1e-5) < 2).any():
        raise ValueError("Linear rigid bodies are not supported")
    mass = np.array([MASS[z] for z in numbers])
    for start in range(0, len(x), 512):
        y = x[start : start + 512]
        tensors = mp.compute.InertiaTensor().compute(
            positions=np.ascontiguousarray(y.reshape(-1, 3), dtype=float),
            masses=np.tile(mass, len(y)),
            partition=np.repeat(np.arange(len(y), dtype=np.uint64), len(mass)),
        )
        moments = np.linalg.eigvalsh(tensors.tensors)
        low = moments[:, 0]
        high = moments[:, -1]
        if ((low < 1.0e-7 * high) & (low > 1.0e-6)).any():
            raise ValueError("Near-linear geometry fails the LAMMPS rigid-body inertia check")


def check_molecule(
    smiles, xyz, box=None, *, molecular=False, single_point=False, dinitrogen=False
):
    if not isinstance(smiles, str) or not smiles or re.search(r"\s", smiles):
        raise ValueError("Use a mapped SMILES without a title")
    m = mapped_mol(smiles)
    info = parse(smiles)
    n = m.n_atoms
    # Only the finite cluster single-point path has been checked on a
    # two-site linear rotor. Do not skip the inertia guard on an MD request.
    nitrogen = (
        dinitrogen
        and single_point
        and box is None
        and n == 2
        and m.n_bonds == 1
        and m.bonds[0]["bond_type"] == 3
        and (m.atomic_numbers() == 7).all()
        and not m.formal_charges().any()
        and not any(m.atoms["sdf_radical"])
    )
    if (
        (n < 3 and not nitrogen)
        or not set(info["z"]) <= set(MASS)
        or any(m.atoms["isotope"])
    ):
        raise ValueError("Need three or more supported non-isotopic atoms outside the N2 probe")
    if box and not molecular and chemistry.distance_matrix(m).max() > 3:
        raise ValueError("Periodic rigid molecules must have bond-graph diameter at most three")
    a = np.asarray(xyz)
    if (
        a.ndim != 3
        or not len(a)
        or a.shape[1:] != (n, 3)
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or any(type(v) not in (int, float) for group in xyz for row in group for v in row)
    ):
        raise ValueError("Supply a list of unwrapped xyz arrays ordered by atom map")
    x = a.astype(float)
    if box and np.max(abs(x)) > 512 * box:
        raise ValueError("Too far outside the unit cell")
    if box is not None or not single_point:
        check_inertia(x, info["z"])
    mp.perceive.validate_stereo(m, x)
    space = mp.Box(mp.core.Cell.undefined())
    d = space.bond_lengths(x, info["bonds"])
    if d.min() < 0.55 or d.max() > 2.8:
        raise ValueError("Check atom order, coordinates in angstroms and covalent geometry")
    if box:
        if molecular:
            # A single real-space intramolecular subtraction must cover every internal pair.
            if space.pair_distance_bounds(x)[:, 1].max() >= CUT:
                raise ValueError("All internal distances must be less than the cutoff")
        _, images = mp.Box.cube(box).wrap(mp.op.center_points(x)[1])
        x -= images[:, None, :] * box
    return x


def dimer(req):
    if req["mode"] not in ("static", "mutual") or req["steps"] > 4096:
        raise ValueError("Unknown dimer mode or too many steps")
    unit = req["molecules"]
    if not isinstance(unit, list) or len(unit) != 2:
        raise ValueError("Expected two molecules")
    items = {}
    for name, v in zip(NAMES, unit, strict=True):
        if not isinstance(v, dict) or set(v) != {"smiles", "xyz"}:
            raise ValueError("Expected mapped SMILES and xyz")
        s = v["smiles"]
        items[name] = (s, check_molecule(s, [v["xyz"]]))
    validate(
        {k: parse(v[0]) for k, v in items.items()},
        np.concatenate([v[1][0] for v in items.values()]),
    )
    return items


def crystal(req):
    box = req["box_A"]
    groups = req["templates"]
    if (
        req["mode"] != "static"
        or req["solver"] not in ("ewald", "pppm")
        or type(box) not in (int, float)
        or not math.isfinite(box)
        or box <= 2 * CUT
        or not isinstance(groups, list)
        or not groups
        or not integer(req["save_every"], 1)
        or req["steps"] % req["save_every"]
    ):
        raise ValueError("Require static, ewald/pppm, side >24 Å and save_every dividing steps")
    items = {}
    charge = 0
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"name", "smiles", "copies"}:
            raise ValueError("Each template needs a name, mapped SMILES and copies")
        name = group["name"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_.+-]+", name)
            or name in items
        ):
            raise ValueError("Invalid or duplicate template name")
        s = group["smiles"]
        x = check_molecule(s, group["copies"], box, molecular=req.get("method") == "molecular")
        items[name] = (s, x)
        charge += len(x) * parse(s)["net"]
    if charge:
        raise ValueError("The cell must be neutral")
    if sum(len(x) for s, x in items.values()) < 2:
        raise ValueError("Use at least two rigid molecules")
    coords = np.concatenate([x.reshape(-1, 3) for s, x in items.values()])
    neighbors = mp.core.NeighborList(INNER)
    neighbors.build(coords, mp.Box.cube(box))
    if neighbors.neighbors(dist_sq=False, disp=False).n_pairs:
        raise ValueError("Sites too close within or across the boundary")
    return items


def decode(req):
    if not isinstance(req, dict) or not integer(req.get("steps"), 0):
        raise ValueError("Need a non-negative step count")
    if set(req) == {"mode", "steps", "molecules"}:
        items = dimer(req)
    elif set(req) - {"method"} == {
        "mode",
        "steps",
        "save_every",
        "solver",
        "box_A",
        "templates",
    }:
        if req.get("method", "overlay") not in ("molecular", "overlay"):
            raise ValueError("Unknown periodic method")
        items = crystal(req)
    else:
        raise ValueError("Unknown fields or missing dimer / periodic inputs")
    domain = sorted({z for s, _ in items.values() for z in parse(s)["z"]})
    return domain, items
