"""Model-independent flexible challenge fixtures, with explicit GAFF2 harmonic host terms."""

from __future__ import annotations

import math
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from native_flexible import export
from nonbonded.identity import digest, parse
from nonbonded.pair_export import MASS

GAFF2 = "2244b58627a85693776d12a0155a292f72b65b4398a03b87958136ad7460c67f"
TYPES = {
    "water": ("ow", "hw", "hw"),
    "methane": ("c3", *["hc"] * 4),
    "chloromethane": ("c3", "cl", "h1", "h1", "h1"),
    "sulfide": ("sh", "hs", "hs"),
    "cf4": ("c3", "f", "f", "f", "f"),
}
SYMBOL = {
    "ow": "O",
    "hw": "H",
    "hc": "H",
    "c3": "C",
    "h1": "H",
    "sh": "S",
    "hs": "H",
    "cl": "Cl",
    "f": "F",
}
DYNAMIC = ("methane", "chloromethane")
NAMES = tuple(TYPES)
PROFILES = tuple(export.MODES)
MOTIONS = ("start", "shift")


def check(path: Path):
    if digest(path) != GAFF2:
        raise ValueError("Unknown host parameter source")
    # The frozen upstream digest is provenance only. All values come from MolPy.
    return GAFF2


def valence(mol, expected, paths):
    """Match the host through GAFF2 and preserve the benchmark's path ordering."""
    gaff = mp.ff.typifier.Gaff2Typifier(missing=mp.ff.typifier.Parmchk())
    if expected == TYPES["water"]:
        # The registered host is the ow/hw water model, not generic alcohol
        # oxygen. Its GAFF2 bonded rows exist without nonbonded water rows.
        if chemistry.numbers(mol) != [8, 1, 1] or chemistry.net_charge(mol):
            raise ValueError("Unexpected water host")
        source = gaff.source_forcefield()
        bond = source.get_styles("bond")[0].get_type_by_name("ow-hw").params
        angle = source.get_styles("angle")[0].get_type_by_name("hw-ow-hw").params
        return dict(
            bonds=[[*path, bond["k"], bond["r0"]] for path in paths[0]],
            angles=[[*path, angle["k"], angle["theta0"]] for path in paths[1]],
        )
    typed = mp.ff.typifier.AtdTypifier(parameter_set="gaff2").typify(mol)
    if tuple(atom["type"] for atom in typed.atoms) != expected:
        raise ValueError("GAFF2 atom types differ from the registered host")
    frame = gaff.typify(typed).to_frame()
    if "impropers" in frame and frame["impropers"].n_rows:
        raise ValueError("Unsupported improper term")
    endpoints = ("atomi", "atomj", "atomk", "atoml")
    result = {}
    for size, (name, order) in enumerate(
        zip(("bonds", "angles", "dihedrals"), paths, strict=True), 2
    ):
        block = frame[name] if name in frame else None
        if not order and block is None:
            result[name] = []
            continue
        if block is None or len(order) != block.n_rows or "estimated" in block:
            raise ValueError("Expected complete, tabulated GAFF2 valence terms")
        rows = {}
        for i in range(block.n_rows):
            path = tuple(int(block[col][i]) + 1 for col in endpoints[:size])
            key = min(path, path[::-1])
            if key in rows:
                raise ValueError("Duplicate GAFF2 valence term")
            if size < 4:
                values = [
                    float(block["k"][i]),
                    float(block["r0" if size == 2 else "theta0"][i]),
                ]
            else:
                phase, n = float(block["phase1"][i]), float(block["periodicity1"][i])
                if "k2" in block or phase not in (0, 180) or not n.is_integer():
                    raise ValueError("Host needs a single harmonic proper")
                values = [float(block["k1"][i]), 1 if phase == 0 else -1, int(n)]
            rows[key] = values
        result[name] = []
        for path in order:
            key = min(tuple(path), tuple(path[::-1]))
            if key not in rows:
                raise ValueError("Host topology differs from GAFF2 assignment")
            result[name].append([*path, *rows.pop(key)])
    return result


def row(name):
    types = TYPES[name]
    symbols = [f"[{SYMBOL[k]}:{i}]" for i, k in enumerate(types, 1)]
    smiles = symbols[0] + "".join(f"({s})" for s in symbols[1:-1]) + symbols[-1]
    n = len(types)

    mol = chemistry.mapped_mol(smiles)
    topology = mol.topology()
    paths = [(v + 1).tolist() for v in (topology.bonds(), topology.angles(), topology.dihedrals())]
    assigned = valence(mol, types, paths)
    bonds, angles = assigned["bonds"], assigned["angles"]
    x = np.zeros((n, 3), dtype=np.float64)
    if n == 3:
        a = np.deg2rad(angles[0][-1])
        x[1, 0] = 1.0
        x[2] = mp.op.axis_angle([0, 0, 1], a)[:, 0]
    else:
        x[1:] = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / math.sqrt(3)
    x[1:] *= np.array([r[-1] for r in bonds])[:, None]
    return smiles, dict(bonds=bonds, angles=angles), x


def sample(name, mode, *, transform="start", steps=0, dt=0.05):
    if name not in NAMES or mode not in PROFILES or transform not in MOTIONS:
        raise ValueError("Unknown test case")
    short, rank, mutual = export.MODES[mode]
    names = ("water",) if name == "water" else (name, "water")
    placement = [
        [0.28, 14.5, 13.1],
        [4.97, 14.1, 13.3],
        [0.11, 10.6, 13.2],
        [3.32, 10.92, 13.0],
    ]
    harmonic, templates, xyz, masses = {}, {}, [], []
    shift = np.array([25.72, -31.32, 9.133]) if transform == "shift" else np.zeros(3)
    for k, label in enumerate(names):
        s, h, x = row(label)
        group = []
        harmonic[label] = h
        for copy in range(4 if name == "water" else 2):
            key = 2 * k + copy
            matrix = mp.op.rotvec_to_matrix(
                np.asarray([0.07, 0.27, -0.54]) + key * np.array([0.91, -0.21, 0.49])
            )
            distortion = 0.004 * np.sin(0.3 + np.arange(x.size).reshape(x.shape) + 2.37 * key)
            points = mp.op.transform_points(x + distortion, matrix.T, placement[key])
            points = mp.op.transform_points(points, np.eye(3), shift)
            group.append(points.tolist())
            masses.extend(MASS[z] for z in parse(s)["z"])
            xyz.extend(points.tolist())
        templates[label] = dict(name=label, smiles=s, copies=group)
    v = np.asarray(
        mp.md.MaxwellBoltzmann(110.0, units="real", seed=137, remove_com=True).velocities(
            np.asarray(xyz), np.asarray(masses)
        )
    )
    start = 0
    part = {}
    for k, t in templates.items():
        shape = np.asarray(t["copies"]).shape
        length = shape[0] * shape[1]
        part[k] = v[start : start + length].reshape(shape).tolist()
        start += length
    return dict(
        templates=list(templates.values()),
        box_A=28.0,
        velocity_A_fs=part,
        steps=steps,
        save_every=steps // 8 if steps else 1,
        short_range=short,
        penetration=True,
        permanent_rank=rank,
        polarization=mutual,
        timestep_fs=dt,
        harmonic=harmonic,
    )
