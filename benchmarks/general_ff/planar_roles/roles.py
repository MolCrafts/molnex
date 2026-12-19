"""Separate geometrical assignment of rigid planar ligand roles from graph prediction."""

from __future__ import annotations

from typing import NamedTuple

import molpy as mp
import numpy as np

from chemistry import features, mapped_mol


class Role(NamedTuple):
    family: str
    center: int
    other: int
    twins: tuple[int, int]
    anchors: tuple[int, int]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


PATTERNS = (
    ("alkene", mp.perceive.SmartsPattern("[#6;!a;D3](~[D1])(~[D1])=[#6;!a;D3](~*)~*")),
    (
        "amide",
        mp.perceive.SmartsPattern("[#7;!a;D3](~[#1;D1])(~[#1;D1])-[#6;!a;D3](=[#8,#16;D1])~*"),
    ),
)


def roles(mol, eq):
    """Find a terminal pair that graph automorphisms necessarily identify."""
    atoms = mol.atoms
    if mol.formal_charges().any() or any(atoms["isotope"]) or any(atoms["sdf_radical"]):
        return []
    z = mol.atomic_numbers()
    found = set()
    for family, pattern in PATTERNS:
        for match in pattern.find_matches(mol):
            center, i, j, other, u, v = (a.row for a in match.atoms)
            if i > j or eq[i] != eq[j] or z[i] != z[j] or eq[u] == eq[v]:
                continue
            # The alkene query can also exchange the two anchors. Their physical
            # order is set by the element and class, independently of a match.
            if (z[u], eq[u]) < (z[v], eq[v]):
                u, v = v, u
            found.add(Role(family, center, other, (i, j), (u, v)))
    return sorted(found, key=lambda role: role.center)


def parse(smiles):
    mol = mapped_mol(smiles)
    g = features(mol)
    return mol, g, roles(mol, g["equivalent"])


def assignment(role, xyz, minimum=0.90):
    """Find the two atom IDs once, without passing coordinates to the network."""
    center, other = role.center, role.other
    x = np.asarray(xyz, dtype=float)
    check(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), "Invalid geometry")
    bond = x[other] - x[center]
    check(mp.op.vector_lengths(bond) > 1e-6, "Degenerate bond")
    axis = mp.op.normalize(bond)
    refs = x[list(role.twins + role.anchors)] - x[[center, center, other, other]]
    # Rotating both transverse projections by the same quarter turn keeps
    # their cosines and avoids cancellation along the common bond axis.
    normals = mp.op.cross_products(axis, refs)
    length = mp.op.vector_lengths(normals)
    check(
        (length > np.maximum(1e-6, 0.2 * mp.op.vector_lengths(refs))).all(),
        "Collinear substituent",
    )
    directions = mp.op.normalize_vectors(normals)[0]
    cos = directions[:2] @ directions[2:].T
    polarity = 1 if cos[0, 0] > 0 else -1
    margin = float(np.min(cos * polarity * np.array([[1, -1], [-1, 1]])))
    check(margin >= minimum, "Undefined planar orientation")
    return (role.twins if polarity == 1 else role.twins[::-1]), margin


def changes(n, installs, values):
    """Apply equal and opposite charge transfers on disjoint pairs of terminal atoms."""
    out = np.zeros(n)
    occupied = set()
    for (pos, neg), delta in zip(installs, values, strict=True):
        check(
            0 <= pos < n
            and 0 <= neg < n
            and neg != pos
            and pos not in occupied
            and neg not in occupied
            and np.isfinite(delta),
            "Ambiguous charge assignment",
        )
        out[pos] = delta
        out[neg] = -delta
        occupied.update([pos, neg])
    check(abs(out.sum()) < 1.0e-12, "Nonconserving adjustment")
    return out
