"""Require complete externally supplied valence terms on a mapped, acyclic topology."""

from __future__ import annotations

import math

import molpy as mp
import numpy as np

import axes
from native_flexible import export as base
from native_flexible import harmonic
from native_rank import selection
from native_tables import frames, inference, schema
from nonbonded.identity import parse
from nonbonded.pair_export import INNER

SCALED = {"permanent_and_penetration": 5.0 / 6.0, "repulsion_and_dispersion": 0.5}
OMITTED = dict.fromkeys(SCALED, 0.0)
KEYS = base.FIELDS | {"scale14"}


def paths(smiles, x, rank):
    """Return each undirected length-1/2/3 path exactly once, in input map order."""
    mol = inference.mapped_mol(smiles)
    desc = parse(smiles)
    topology = mol.topology()
    atoms = mol.atoms
    n = mol.n_atoms
    if (
        n < 3
        or desc["net"]
        or mol.n_bonds != n - 1
        or mol.formal_charges().any()
        or any(atoms["sdf_radical"])
        or any(atoms["isotope"])
        or topology.n_components != 1
        or (mol.bonds["bond_type"] != 1).any()
    ):
        raise ValueError("Require neutral, ordinary-isotope single-bond trees")
    depth = topology.distance_matrix()
    if depth.max() > 4:
        raise ValueError("Unsupported graph diameter above four bonds")
    space = mp.Box(mp.core.Cell.undefined())
    if x.shape[1:] != (n, 3) or space.pair_distance_bounds(x)[:, 0].min() < INNER:
        raise ValueError("Invalid intramolecular contact")
    # Every path in a tree is unique. Keep the external one-based map
    # numbering and the table order by lower and upper endpoint.
    rows = []
    for paths in (topology.bonds(), topology.angles(), topology.dihedrals()):
        chains = [tuple(i + 1 for i in p) for p in paths.tolist()]
        rows.append(sorted((min(p, p[::-1]) for p in chains), key=lambda p: (p[0], p[-1])))
    sine, _ = space.bond_angle_components(x, topology.angles())
    if (sine < 1e-3).any():
        raise ValueError("Collinear internal angle")
    if rank:
        g = inference.graph(desc["z"], inference.features(mol))
        recipes = axes.recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
        if not set(recipes[:, 0]) <= set(harmonic.KINDS):
            raise ValueError("Unsupported R1 local frame in a flexible tree")
    return tuple(rows)


def torsions(values, paths):
    if not isinstance(values, list) or len(values) != len(paths):
        raise ValueError("Need one harmonic proper term per three-bond path")
    index = {j: k for k in paths for j in (k, k[::-1])}
    given = {}
    for row in values:
        if (
            not isinstance(row, list)
            or len(row) != 7
            or not all(type(i) is int for i in row[:4])
            or type(row[4]) not in (int, float)
            or not math.isfinite(row[4])
            or row[4] <= 0
            or type(row[5]) is not int
            or row[5] not in (-1, 1)
            or type(row[6]) is not int
            or row[6] not in range(1, 7)
        ):
            raise ValueError("Use i,j,k,l,K,d,n with positive K, d=±1 and n from 1 to 6")
        actual = index.get(tuple(row[:4]))
        if actual is None or actual in given:
            raise ValueError("Unknown, duplicated or reversed proper term")
        given[actual] = [float(row[4]), row[5], row[6]]
    return [[*p, *given[p]] for p in paths]


def decode(req):
    if not isinstance(req, dict) or set(req) not in (KEYS, KEYS | {base.VELOCITY}):
        raise ValueError("Provide periodic templates, harmonic terms, scale14 and all settings")
    cfg = selection.flags(
        dict({k: req[k] for k in selection.SETTINGS}, steps=req["steps"], molecules=[])
    )
    if (
        cfg["short_range"],
        cfg["permanent_rank"],
        cfg["polarization"],
    ) not in base.MODES.values():
        raise ValueError("Unsupported flexible nonbonded combination")
    if type(req["timestep_fs"]) not in (float, int) or req["timestep_fs"] not in (0.025, 0.05):
        raise ValueError("The tested timesteps are 0.025 and 0.05 fs")
    scale = req["scale14"]
    if (
        not isinstance(scale, dict)
        or not all(type(y) in (int, float) for y in scale.values())
        or scale not in (SCALED, OMITTED)
        or (scale == OMITTED and req["steps"] != 0)
    ):
        raise ValueError(
            "Use 5/6 electrostatic and 1/2 short-range scaling, or omit both for run 0"
        )
    if base.VELOCITY in req and req[base.VELOCITY] is None:
        raise ValueError("Remove the velocity field to start at rest")
    core = {k: req[k] for k in base.box.FIELDS}
    z, items = schema.decode(dict(core, mode="static", solver="ewald", method="molecular"))
    table = req["harmonic"]
    if (
        not isinstance(table, dict)
        or set(table) != set(items)
        or req["box_A"] > 32
        or req["steps"] > 4096
        or len({s for s, _ in items.values()}) != len(items)
    ):
        raise ValueError(
            "Provide distinct templates with matching valence tables in a supported cell"
        )
    terms = {}
    for name, (s, x) in items.items():
        bonds, angles, proper = paths(s, x, cfg["permanent_rank"])
        row = table[name]
        if not isinstance(row, dict) or set(row) != {"bonds", "angles", "dihedrals"}:
            raise ValueError("Provide all three valence lists per template")
        terms[name] = dict(
            bonds=harmonic.coefficients(row["bonds"], bonds, 2),
            angles=harmonic.coefficients(row["angles"], angles, 3),
            dihedrals=torsions(row["dihedrals"], proper),
        )
    if not any(row["dihedrals"] for row in terms.values()):
        raise ValueError("Use flexible for systems without proper torsions")
    return cfg, items, z, terms, harmonic.velocities(req.get(base.VELOCITY), items)


def write_dihedrals(path, instances, table):
    frame = mp.io.read_lammps_data(path, atom_style="amoeba")
    a = frame["atoms"]
    ids = a["id"]
    if (
        "angles" not in frame
        or "dihedrals" in frame
        or frames.TINKER not in a
        or not set(frames.VELOCITY) <= set(a.keys())
        or not np.array_equal(ids, np.arange(1, len(ids) + 1))
    ):
        raise ValueError("Invalid valence layout")
    types = {}
    labels = []
    paths = []
    for group in instances:
        offset = group["start_id"] - 1
        for row in table[group["name"]]["dihedrals"]:
            labels.append(types.setdefault(tuple(row[4:]), len(types) + 1))
            path_rows = tuple(offset + i - 1 for i in row[:4])
            if any(
                k < 0 or k >= len(ids) or a["mol_id"][k] != group["molecule"] for k in path_rows
            ):
                raise ValueError("Incorrect molecular mapping")
            paths.append(path_rows)

    def canonical(t):
        return min(tuple(t), tuple(t[::-1]))

    expected = mp.Topology.from_frame(frame).dihedrals()
    if (
        not labels
        or len(paths) != len(expected)
        or {canonical(t) for t in paths} != {canonical(t) for t in expected}
    ):
        raise ValueError("Missing or unexpected dihedral")
    i, j, k, l = np.asarray(paths, dtype=np.uint64).T
    frame["dihedrals"] = mp.Block(
        dict(type_id=np.asarray(labels, dtype=np.uint64), atomi=i, atomj=j, atomk=k, atoml=l)
    )
    path.write_bytes(frames.encode(frame, amoeba=True))
    return [f"dihedral_coeff {j} {k:.17g} {d} {n}" for (k, d, n), j in types.items()], len(labels)
