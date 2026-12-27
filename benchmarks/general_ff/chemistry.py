"""MolPy molecular graphs shared by the R137 encoder and the classical optimizer.

The graph itself remains a molpy.Atomistic. Native queries report current
atom or bond table rows. Atom maps are the external one-based identities.
"""

from __future__ import annotations

import hashlib
import json
from copy import copy
from functools import cached_property

import molpy as mp
import numpy as np

from reference import ELEMENTS

HYBRID = mp.perceive.Hybridization
# R137 encoder weights indexed by MolPy bond class. Use bond_number for valences.
BOND_ORDER = (0.0, 1.0, 2.0, 3.0, 1.5)
SCAFFOLD_VERSION = "molpy-scaffold-v1"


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


def net_charge(mol):
    return mol.net_formal_charge()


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


def reorder(mol, rows):
    """Permute all atom rows, keeping the graph and stereo reference order."""
    return mp.core.AtomMap.from_rows(rows).reorder(mol)


def correspondence(query, target, *, stereo=True):
    """Return the target row of each query atom, or [] if no bijection exists."""
    results = mp.perceive.perceive_atom_mappings(query, target, stereo=stereo)
    return results[0] if results else []


def map_order(mol):
    return mp.core.AtomMap.from_molecule(mol).rows


def mapped_mol(smiles):
    """Validate a closed-shell explicit graph, then order atoms by map number."""
    mol = read_graph(smiles)
    mapping = mp.core.AtomMap.from_molecule(mol)
    check_explicit(mol)
    mol = mapping.reorder(mol)
    mol.clear_atom_property("atom_map")
    return mol


def mapped_text(mol):
    """Write every atom in a graph with a unique one-based row label."""
    graph = copy(mol)
    mp.core.AtomMap.identity(graph.n_atoms).assign(graph)
    return mp.io.smiles.write_smiles(
        graph, canonical=False, hydrogens="explicit_all", include_stereo=True
    )


def canonical_text(mol, *, stereo=True, isotopes=True):
    """Canonical identity with the same hydrogen representation on every input.

    A bare atom and the same atom after folding drawn H may have different
    bracket annotations. Expand both before ordering and omit the external
    map numbers. This leaves the caller's graph and coordinates untouched.
    """
    graph = copy(mol)
    graph.clear_atom_property("atom_map")
    if not isotopes:
        graph.clear_atom_property("isotope")
    return mp.io.smiles.write_smiles(
        mp.perceive.add_hydrogens(graph),
        canonical=True,
        hydrogens="explicit_all",
        include_stereo=stereo,
    )


def explicit_smiles(text):
    """Expand an unmapped molecule. A supplied map must cover every atom."""
    mol = read_graph(text)
    if any(mol.atoms["atom_map"]):
        map_order(mol)
        check_explicit(mol)
        return text
    graph = mp.perceive.add_hydrogens(mol)
    check_explicit(graph)
    return mapped_text(graph)


def geometry_graph(elements, xyz, scale, *, confirm=()):
    """Construct a MolPy connectivity graph, retaining all supplied Cartesian rows."""
    points = np.ascontiguousarray(xyz, dtype=float)
    if len(elements) == 0 or points.shape != (len(elements), 3) or not np.isfinite(points).all():
        raise ValueError("Invalid atom coordinates")
    z = np.asarray(elements)
    if z.ndim != 1 or z.dtype.kind not in "iu":
        raise ValueError("Expected one integer atomic number per atom")
    frame = mp.Frame({"atoms": {"atomic_number": z}})
    frame.coords = points
    graph = mp.Atomistic.from_frame(frame)
    topology = mp.perceive.perceive_connectivity(graph, float(scale))
    pairs = topology.bonds()
    for second in confirm:
        comparison = mp.perceive.perceive_connectivity(graph, float(second))
        if not np.array_equal(pairs, comparison.bonds()):
            raise ValueError("Ambiguous connectivity at alternate covalent radius scale")
    graph.assign_connectivity(topology)
    return graph


def localize(mol, *, charge, stereo=True):
    """Assign explicit-H Lewis structure, aromaticity, and optional 3-D stereo."""
    mp.perceive.assign_lewis_structure(mol, charge=int(charge))
    standardize(mol)
    check_explicit(mol)
    if net_charge(mol) != charge:
        raise ValueError("Wrong molecular charge")
    if stereo:
        mp.perceive.assign_stereo(mol)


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


def sdf_molecules(path):
    with mp.io.sdf.SdfReader(path) as frames:
        for frame in frames:
            yield sdf_graph(frame)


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


class TypingError(ValueError):
    """No complete parameter assignment from the requested native typifier."""


class EmbeddingError(ValueError):
    """A conformer could not be embedded in the supplied graph order."""


class RelaxationError(ValueError):
    """The geometry did not reach the convergence criterion."""


def potential(mol, method="MMFF94s"):
    """Compile a native empirical force field on the current atom ordering."""
    if method == "MMFF94s":
        typifier = mp.ff.typifier.Mmff94sTypifier()
    elif method == "MMFF94":
        typifier = mp.ff.typifier.Mmff94Typifier()
    elif method == "UFF":
        typifier = mp.ff.typifier.UffTypifier()
    else:
        raise ValueError(f"Unknown force field {method}")
    try:
        typed = typifier.typify(mol)
        frame = typed.to_frame()
        forcefield = typifier.forcefield()
        if method == "UFF":
            # Finite isolated molecules can cross the hard cutoff during a line search.
            forcefield.get_style("pair", "uff_lj").set(cutoff_factor=0.0)
        result = mp.ff.PotentialCompiler(forcefield).compile(frame)
    except (RuntimeError, ValueError) as exc:
        raise TypingError(f"Cannot type {method} graph: {exc}") from exc
    if (
        numbers(typed) != numbers(mol)
        or typed.topology().bonds().tolist() != mol.topology().bonds().tolist()
    ):
        raise ValueError("Typing changed the atom order or bonds")
    return result


def relax(mol, seed, *, method="MMFF94s", max_steps=1500):
    """Embed and minimize with MolPy. Commit coordinates only on convergence."""
    try:
        x = np.ascontiguousarray(coordinates(mol, seed), dtype=np.float64)
    except (ValueError, RuntimeError) as exc:
        raise EmbeddingError(f"Failed to embed with seed {seed}: {exc}") from exc
    embedded = copy(mol)
    embedded.coords = x
    field = potential(embedded, method)
    report = mp.optimize.Lbfgs(field, max_steps=max_steps, fmax=1e-4).minimize_coords(x)
    if not report.converged or not np.isfinite(x).all() or not np.isfinite(report.final_energy):
        raise RelaxationError(f"{method} relaxation failed: {report}")
    try:
        mp.perceive.validate_stereo(embedded, x)
    except ValueError as exc:
        raise RelaxationError(f"{method} relaxation violated stereo: {exc}") from exc
    mol.coords = x
    return report


def write_sdf(path, mol, title):
    """Write one 3-D molecule in the existing atom order."""
    frame = mol.to_frame()
    frame.meta["title"] = title
    frame.meta["sdf_dimension"] = "3D"
    mp.io.write_sdf(path, frame)


def group_key(mol):
    """Map-, coordinate- and stereo-independent native scaffold partition."""
    elements, edges = mp.perceive.perceive_scaffold_signature(mol, acyclic_heavy=True)
    payload = json.dumps([SCAFFOLD_VERSION, elements, edges], separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def distance_matrix(mol):
    return mol.topology().distance_matrix()


def adjacency(mol, *, use_order=False):
    matrix = mol.topology().adjacency_matrix(orders(mol) if use_order else None)
    return matrix if use_order else matrix.astype(int)


def nonlinear_angles(mol):
    hybrid = mp.perceive.perceive_hybridizations(mol)
    return [(i, j, k) for i, j, k in mol.topology().angles().tolist() if hybrid[j] != HYBRID.Sp]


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
