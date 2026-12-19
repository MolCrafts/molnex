"""MolPy input preparation for the compact encoder and classical force field.

The molecular graph always stays in MolPy. Map numbers identify atoms on disk.
All model inputs and geometric checks address rows in map order, starting at 0.
"""

from __future__ import annotations

import math
from copy import copy
from functools import cached_property

import molpy as mp
import numpy as np

from .validation import ELEMENTS, require

HYBRID = mp.perceive.Hybridization
BOND_ORDER = (0.0, 1.0, 2.0, 3.0, 1.5)


def read_graph(text):
    """Read one molecular SMILES and localize aromatic bonds with MolPy."""
    if not isinstance(text, str) or not text or any(c.isspace() for c in text):
        raise ValueError("Expected a nonempty molecular SMILES without whitespace")
    mol = mp.io.smiles.read_smiles(text).to_atomistic()
    standardize(mol)
    return mol


def standardize(mol):
    if mol.n_atoms == 0 or mol.topology().n_components != 1:
        raise ValueError("Expected one connected graph")
    mp.perceive.assign_aromaticity(mol, reperceive=True)
    bonds = mol.bonds
    if not set(bonds["bond_type"].tolist()) <= {1, 2, 3, 4} or not all(bonds["bond_number"]):
        raise ValueError("Invalid or unlocalized bond order")


def numbers(mol):
    return mol.atomic_numbers().tolist()


def orders(mol):
    return np.take(BOND_ORDER, mol.bonds["bond_type"].astype(np.intp, copy=False)).tolist()


def check_explicit(mol):
    unsupported = set(numbers(mol)).difference(ELEMENTS)
    if unsupported:
        raise ValueError(f"Unsupported atomic number {min(unsupported)}")
    atoms = mol.atoms
    if any(atoms["sdf_radical"]) or any(atoms["h_count"]):
        raise ValueError("Expected mapped hydrogen and a closed shell")
    if any(v != 0 for v in mp.perceive.perceive_valence_deficits(mol)):
        raise ValueError("Expected explicit hydrogen and a closed shell with valid valence")


def domain(mol):
    """Return the first unsupported feature of an explicit valence graph."""
    if not 2 <= mol.n_atoms <= 80:
        return "size"
    if mol.formal_charges().any():
        return "formal_charges"
    if any(mol.atoms["isotope"]):
        return "isotope"
    degrees = mol.topology().neighbor_counts()
    if (degrees > 4).any() or ((mol.atomic_numbers() == 1) & (degrees != 1)).any():
        return "degree"
    if not set(mol.bonds["bond_type"].tolist()) <= {1, 2, 3, 4}:
        return "bond_order"
    return None


def torsion_paths(top, hybrid):
    """Return proper paths and planar centers for both compilation and replay."""
    # Linear central atoms have no defined torsion. Each trigonal sp2
    # center contributes three cyclic out-of-plane terms in the table.
    proper = [p for p in top.dihedrals().tolist() if HYBRID.Sp not in (hybrid[p[1]], hybrid[p[2]])]
    planar = [p for p in top.impropers().tolist() if hybrid[p[0]] == HYBRID.Sp2]
    return proper, planar


def _in_map_order(mol):
    mapping = mp.core.AtomMap.from_molecule(mol)
    check_explicit(mol)
    graph = mapping.reorder(mol)
    graph.clear_atom_property("atom_map")
    return graph


def mapped_mol(smiles):
    """Validate a closed-shell explicit graph and order atoms by map number."""
    return _in_map_order(read_graph(smiles))


def mapped_text(mol):
    """Write every atom in a graph with a unique one-based row label."""
    graph = copy(mol)
    mp.core.AtomMap.identity(graph.n_atoms).assign(graph)
    return mp.io.smiles.write_smiles(
        graph, canonical=False, hydrogens="explicit_all", include_stereo=True
    )


def _expand(mol):
    graph = mp.perceive.add_hydrogens(mol)
    check_explicit(graph)
    return mapped_text(graph)


def explicit_smiles(text):
    """Expand missing hydrogens unless the caller supplied a complete map."""
    mol = read_graph(text)
    if any(mol.atoms["atom_map"]):
        mp.core.AtomMap.from_molecule(mol)
        check_explicit(mol)
        return text
    return _expand(mol)


def prepare(smiles):
    """Return the table SMILES and its validated, reusable MolPy molecule.

    For an unmapped input the writer determines the bond traversal of the
    delivered table. Read that mapping once to preserve the model's edge
    order, including the direction of ring-closure bonds.
    """
    mol = read_graph(smiles)
    if not any(mol.atoms["atom_map"]):
        smiles = _expand(mol)
        mol = read_graph(smiles)
    mol = _in_map_order(mol)
    reason = domain(mol)
    require(reason is None, f"Outside the neutral explicit-H domain ({reason})")
    return smiles, mol


def sdf_graph(frame, *, require_3d=False, add_hydrogens=False):
    """Use SDF row order for correspondence between elements and coordinates."""
    if require_3d and frame.meta.get("sdf_dimension") != "3D":
        raise ValueError("Expected 3D coordinates")
    mp.Element.fill_atomic_numbers(frame)
    mol = mp.Atomistic.from_frame(frame)
    if any(mol.atoms["sdf_radical"]):
        raise ValueError("Unsupported SDF radical")
    standardize(mol)
    if add_hydrogens:
        mol = mp.perceive.add_hydrogens(mol)
        # A stated valence must agree with the resulting localized graph.
        declared = mol.atoms["sdf_valence"]
        drawn = mp.perceive.perceive_explicit_valences(mol)
        for v, valence in zip(declared, drawn, strict=True):
            if v and (0 if v == 15 else v) != valence:
                raise ValueError("Conflicting SDF valence")
        check_explicit(mol)
    if require_3d:
        mp.perceive.validate_stereo(mol)
        mp.perceive.assign_stereo(mol)
    return mol


def coordinates(mol, seed):
    """Generate a reproducible, unrelaxed starting geometry in Å."""
    engine = mp.conformer.Conformer(add_hydrogens=False, seed=int(seed))
    embedded, _ = engine.generate(mol)
    xyz = np.asarray(embedded.coords, dtype=float)
    if (
        numbers(embedded) != numbers(mol)
        or xyz.shape != (mol.n_atoms, 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid embedded coordinates")
    return xyz


def ordered_coordinates(atoms, z):
    """Bind [map, Z, x, y, z] rows to the template's atom order with MolPy."""
    require(isinstance(atoms, (list, tuple)) and len(atoms) == len(z), "Atom count")
    require(
        all(
            isinstance(row, (list, tuple))
            and len(row) == 5
            and type(row[0]) is int
            and type(row[1]) is int
            and all(type(v) in (float, int) and math.isfinite(v) for v in row[2:])
            for row in atoms
        ),
        "Use [map,Z,x,y,z] in angstrom",
    )
    mapping = mp.core.AtomMap([a[0] for a in atoms])
    return mapping.coordinates(
        [a[1] for a in atoms], np.asarray([a[2:] for a in atoms], dtype=np.float64), z
    )


def validate_covalent(mol, xyz, *, space, topology, radii):
    """Validate one or many conformations using the same graph and Å limits."""
    require(xyz.ndim in (2, 3) and xyz.shape[-2:] == (mol.n_atoms, 3) and len(xyz), "Atom count")
    require(np.isfinite(xyz).all(), "Nonfinite coordinates")
    mp.perceive.validate_stereo(mol, xyz)
    findings = space.covalent_violations(
        xyz,
        topology,
        radii,
        bond_ratio=(0.65, 1.30),
        min_contact_ratio=1.10,
        bond_length=(0.55, 2.8),
    )
    if findings:
        first = findings[0]
        i, j = first.pair
        frame = f" in frame {first.frame + 1}" if xyz.ndim == 3 else ""
        if first.kind == "short_contact":
            raise ValueError(f"Nonbonded clash at {i + 1}-{j + 1}{frame}")
        raise ValueError(f"Check bond {i + 1}-{j + 1}{frame} and angstrom units")


class Perception:
    """Native side tables for one immutable-in-use MolPy graph."""

    def __init__(self, mol):
        self.mol = mol
        self.top = mol.topology()
        self.z = numbers(mol)
        self.hybrid = mp.perceive.perceive_hybridizations(mol)
        self.conjugated = mp.perceive.perceive_conjugated_bonds(mol)
        self.pairs = self.top.bonds().astype(np.int64)
        self.orders = orders(mol)
        self.rings = mp.perceive.perceive_relevant_rings(mol)

    @cached_property
    def sizes(self):
        return self.rings.atom_ring_sizes()

    @cached_property
    def ring_paths(self):
        return self.rings.path_ring_sizes(4)


def node_features(mol, *, ring_basis="relevant"):
    """Element columns, 3–6 member ring flags and the encoder's count scale."""
    return mp.perceive.perceive_atom_features(
        mol, ELEMENTS, ring_sizes=(3, 4, 5, 6), degree_scale=0.25, ring_basis=ring_basis
    )


def features(mol, *, ring_basis="relevant"):
    """R137 layout in MolPy row order. New graphs include all tied minimum rings."""
    node = node_features(mol, ring_basis=ring_basis)
    edge = mp.perceive.perceive_bond_features(mol)
    pairs = mol.topology().bonds().astype(np.int64)
    # Local axes compare ranks of distinct neighbours of the same element.
    # Representative row numbers would change those axes on renumbering.
    equiv = np.asarray(mp.perceive.perceive_symmetry_ranks(mol), dtype=np.int64)
    return dict(node=node, edge=edge, pairs=pairs, formal=node[:, 12].copy(), equivalent=equiv)
