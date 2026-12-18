"""Detect unstable graph frames prior to label generation, with bounded re-embedding."""

from __future__ import annotations

import molpy as mp
import numpy as np

import axes
import chemistry
from chemistry import features, mapped_mol
from generalization import organic
from nonbonded.identity import hashtext, parse

SINE = 1.0e-3
MIN_ANGLE = 45.0
MAX_ANGLE = 160.0


def inspect(smiles, xyz):
    mol = mapped_mol(smiles)
    x = np.asarray(xyz, dtype=float)
    if x.shape != (mol.n_atoms, 3) or not np.isfinite(x).all():
        raise ValueError("Invalid mapped coordinates")
    z = mol.atomic_numbers()
    f = features(mol)
    recipe = axes.recipes(z, f["pairs"], f["equivalent"], f["node"])
    flags = []
    angles = []
    volumes = []
    sines = []

    space = mp.Box(mp.core.Cell.undefined())
    topology = mol.topology()
    paths = topology.angles().tolist()
    tetrahedral = (z == 6) & (mol.formal_charges() == 0) & (topology.neighbor_counts() == 4)
    tetrahedral[topology.bonds()[mol.bonds["bond_type"] != 1]] = False

    def vectors(center, refs):
        d = x[list(refs)] - x[center]
        length = space.bond_lengths(x, [(center, t) for t in refs])
        if length.min() < 1.0e-7:
            raise ValueError("Coincident local references")
        return mp.op.normalize_vectors(d)[0]

    for i, (kind, a, b, _) in enumerate(recipe):
        if kind in (axes.ZX, axes.BISECT):
            sine = float(space.bond_angle_components(x, [(a, i, b)])[0][0])
            sines.append(sine)
            if sine < SINE:
                flags.append(dict(reason="axis", center=i, refs=[int(a), int(b)], value=sine))
        if not tetrahedral[i]:
            continue
        refs = topology.neighbors(i)
        directions = vectors(i, refs)
        u, v, w = directions[1:] - directions[0]
        volumes.append(float(abs(mp.op.cross_products(u, v) @ w)))
        triples = [path for path in paths if path[1] == i]
        for (p, _, q), value in zip(triples, space.bond_angles(x, triples), strict=True):
            angle = float(np.degrees(value))
            angles.append(angle)
            if angle < MIN_ANGLE or angle > MAX_ANGLE:
                flags.append(dict(reason="tetrahedron", center=i, refs=[p, q], value=angle))
    return dict(
        flags=flags,
        angle_min=min(angles, default=None),
        angle_max=max(angles, default=None),
        volume=min(volumes, default=None),
        sine=min(sines, default=None),
    )


def retry(raw, index):
    """Generate one new *unlabelled* conformer, in the same chemistry domain as stage 64."""
    mol = mp.perceive.add_hydrogens(chemistry.read_graph(raw))
    if (
        chemistry.net_charge(mol)
        or any(mol.atoms["sdf_radical"])
        or mol.topology().n_components != 1
    ):
        raise ValueError("Expected a neutral MMFF94s graph")
    key = organic.key(mol)
    seed = int(hashtext(f"general-ff-102|{key}|{index}")[:8], 16) % (2**31 - 1)
    chemistry.relax(mol, seed)
    x = mol.coords
    z = chemistry.numbers(mol)
    bonds, contacts = mp.Box(mp.core.Cell.undefined()).covalent_ratio_bounds(
        x, mol.topology(), mol.covalent_radii()
    )
    low, high = bonds if bonds is not None else (1.0, 1.0)
    checks = [
        min(low, 1.0),
        max(high, 1.0),
        min(9.0, contacts[0]) if contacts is not None else 9.0,
    ]
    if not np.isfinite(x).all() or checks[0] < 0.68 or checks[1] > 1.32 or checks[2] < 1.11:
        raise ValueError("Implausible distances")
    mp.core.AtomMap.identity(mol.n_atoms).assign(mol)
    text = mp.io.smiles.write_smiles(
        mol, canonical=True, hydrogens="explicit_all", include_stereo=True
    )
    graph = parse(text)
    if graph["key"] != key or graph["z"] != z:
        raise ValueError("Changed chemical identity")
    coords = mp.op.transform_points(x, np.eye(3), -mp.op.centroid(x))
    if inspect(text, coords)["flags"]:
        raise ValueError("Unstable geometry")
    return dict(
        key=key,
        smiles=text,
        z=z,
        bonds=graph["bonds"],
        x=coords,
        raw=raw,
        check=checks,
        relax="MMFF94s",
        seed=seed,
        attempt=index,
        requires_new_labels=True,
    )


def structure(raw, *, attempts=8):
    """Use for a fresh neutral gas-phase data set, before generating any dimer labels."""
    if type(attempts) is not int or attempts < 0 or attempts > 64:
        raise ValueError("Use a bounded number of attempts")
    original = organic.structure(raw)
    if original["relax"] != "MMFF94s":
        raise ValueError("Missing MMFF94s")
    if not inspect(original["smiles"], original["x"])["flags"]:
        return original
    for index in range(1, attempts + 1):
        try:
            candidate = retry(raw, index)
        except ValueError:
            continue
        if any(candidate[k] != original[k] for k in ("key", "z", "bonds")):
            raise ValueError("Changed reference graph")
        return candidate
    raise ValueError("No stable replacement within the embedding budget")
