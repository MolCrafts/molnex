"""Validate a host-provided harmonic bond and angle table and write native LAMMPS records."""

from __future__ import annotations

import math

import molpy as mp
import numpy as np

import axes
from native_tables import frames, inference
from nonbonded.identity import parse

KINDS = {axes.NONE: "none", axes.AXIAL: "z", axes.ZX: "z-then-x", axes.BISECT: "bisector"}


def graph(smiles, xyz, rank):
    info = parse(smiles)
    mol = inference.mapped_mol(smiles)
    topology = mol.topology()
    degree = topology.neighbor_counts().tolist()
    n = len(degree)
    if (
        n < 3
        or info["net"]
        or sorted(degree) != [1] * (n - 1) + [n - 1]
        or mol.formal_charges().any()
        or any(mol.atoms["sdf_radical"])
        or (mol.bonds["bond_type"] != 1).any()
    ):
        raise ValueError(
            "Require a neutral single-bond tree with one central atom and only terminal neighbors"
        )
    center = degree.index(n - 1)
    tips = sorted(topology.neighbors(center))
    bonds = [(center + 1, i + 1) for i in tips]
    paths = topology.angles()
    angles = sorted(tuple(i + 1 for i in path) for path in paths.tolist())
    sine, _ = mp.Box(mp.core.Cell.undefined()).bond_angle_components(xyz, paths)
    if (sine < 1e-3).any():
        raise ValueError("Collinear angle")
    if rank:
        data = inference.graph(info["z"], inference.features(mol))
        recipe = axes.recipes(*(data[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
        if not set(recipe[:, 0]) <= set(KINDS):
            raise ValueError("Unsupported R1 local axes for flexible motion")
    return bonds, angles


def coefficients(rows, expected, n):
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("One coefficient for each bond and angle is required")
    out = {}
    index = {v: v for v in expected}
    index.update({v[::-1]: v for v in expected})
    for r in rows:
        if (
            not isinstance(r, list)
            or len(r) != n + 2
            or any(type(i) is not int for i in r[:n])
            or not all(type(i) in (float, int) and math.isfinite(i) and i > 0 for i in r[n:])
            or (n == 3 and r[-1] >= 180)
        ):
            raise ValueError("Use map IDs and positive K, equilibrium length or angle in degrees")
        key = index.get(tuple(r[:n]))
        if key is None or key in out:
            raise ValueError("Duplicate or unknown bonded term")
        out[key] = [float(v) for v in r[n:]]
    return [[*k, *out[k]] for k in expected]


def decode(table, items, rank):
    if not isinstance(table, dict) or set(table) != set(items):
        raise ValueError("A harmonic table is required for each template")
    normalized = {}
    for name, (smiles, x) in items.items():
        rows = table[name]
        if not isinstance(rows, dict) or set(rows) != {"bonds", "angles"}:
            raise ValueError("This interface supports only harmonic bonds and angles")
        b, a = graph(smiles, x, rank)
        normalized[name] = dict(
            bonds=coefficients(rows["bonds"], b, 2), angles=coefficients(rows["angles"], a, 3)
        )
    return normalized


def velocities(values, items):
    if values is None:
        return np.zeros((sum(len(x) * x.shape[1] for _, x in items.values()), 3), dtype=np.float64)
    if not isinstance(values, dict) or set(values) != set(items):
        raise ValueError("Supply per-atom initial velocities for all templates")
    parts = []
    for name, (_, x) in items.items():
        v = np.asarray(values[name])
        if (
            v.shape != x.shape
            or v.dtype.kind not in "fiu"
            or not np.isfinite(v).all()
            or any(
                type(q) not in (int, float) for copy in values[name] for row in copy for q in row
            )
        ):
            raise ValueError("The velocities in angstrom/fs must follow copy and atom-map order")
        parts.append(v.astype(np.float64).reshape(-1, 3))
    return np.concatenate(parts)


def terms(instances, table, kind):
    classes = {}
    records = []
    for group in instances:
        offset = group["start_id"] - 1
        for row in table[group["name"]][kind]:
            coeff = tuple(row[-2:])
            idx = classes.setdefault(coeff, len(classes) + 1)
            records.append([len(records) + 1, idx, *(offset + i for i in row[:-2])])
    name = kind[:-1] + "_coeff"
    lines = [f"{name} {ix} {k:.17g} {v:.17g}" for (k, v), ix in classes.items()]
    return records, lines


def write(path, instances, table, velocity):
    bonds, bc = terms(instances, table, "bonds")
    angles, ac = terms(instances, table, "angles")
    frame = frames.with_velocity(path, velocity)
    previous = frame["bonds"]
    old_ids = {
        tuple(sorted((int(i) + 1, int(j) + 1)))
        for i, j in zip(previous["atomi"], previous["atomj"], strict=True)
    }
    if (
        old_ids != {tuple(sorted(r[2:])) for r in bonds}
        or len(old_ids) != len(bonds)
        or len(previous["atomi"]) != len(bonds)
        or "angles" in frame
        or not np.all(previous["type_id"] == 1)
    ):
        raise ValueError("Bond coverage does not match the mapped topology")
    for name, rows, columns in (
        ("bonds", bonds, ("atomi", "atomj")),
        ("angles", angles, ("atomi", "atomj", "atomk")),
    ):
        _, typ, *sites = np.asarray(rows, dtype=np.uint64).T
        frame[name] = mp.Block(
            dict(type_id=typ, **{k: v - 1 for k, v in zip(columns, sites, strict=True)})
        )
    path.write_bytes(frames.encode(frame, amoeba=True))
    return "\n".join([*bc, *ac]), len(bonds), len(angles)
