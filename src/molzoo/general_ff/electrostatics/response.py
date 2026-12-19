"""Graph-conditioned dipole response for the compact isolated electrostatic tables.

All references are fixed by a MolPy graph and a model. No Cartesian positions,
response coefficients from another model, or runtime network calls enter them.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

from ..validation import numbers, require
from .spec import WIDTHS

# Channel order is fixed by mnx-deformation-129. The local arm includes only
# stretch, bend, tilt and plane. The full arm adds third, remote and offset.
_SCALES = np.array((0.5, 0.25, 0.15, 0.5, 1.5, 1.5, 0.02))
_SCALES.flags.writeable = False
_MODES = ("local", "all")


def validate(row, packed, arm):
    """Check the response part of a saved book without loading model weights."""
    require(
        type(packed) is dict and set(packed) == {"sites", "lengths", "cosines"} and arm in _MODES,
        "Unknown response",
    )
    n = len(row["z"])
    bonds = np.asarray(row["bonds"])
    require(
        bonds.ndim == 2
        and bonds.shape[1] == 2
        and bonds.dtype.kind in "iu"
        and np.all((bonds >= 0) & (bonds < n)),
        "Invalid response bonds",
    )
    topology = mp.Topology(n)
    topology.add_bonds(bonds.tolist())
    sites = numbers(packed["sites"], (n, len(_SCALES))).astype(float, copy=False)
    lengths = numbers(packed["lengths"], (len(bonds),))
    cosines = numbers(packed["cosines"], (len(topology.angles()),))
    require(
        np.all(abs(sites) <= 100)
        and np.all((lengths >= 0.80) & (lengths <= 2.85))
        and np.all((cosines >= -1.0) & (cosines <= 0.70)),
        "Invalid response parameters",
    )
    require(arm == "all" or not np.any(sites[:, 4:]), "Disabled interaction present")


def _equivalent(values, groups):
    """Use MolPy's compact class labels to pool all feature columns together."""
    pooled = (groups.membership_matrix().T @ values) / groups.counts[:, None]
    return pooled[groups.indices]


def _product(u, v):
    return (u[:, :, None] * v[:, None, :]).reshape(len(u), u.shape[1] * v.shape[1])


def _endpoints(a, b):
    return a + b, abs(a - b), a * b


class Response:
    """Prepare the weight-independent rows once for all ranks and motion modes."""

    def __init__(self, mol, features, recipe):
        n = mol.n_atoms
        top = mol.topology()
        bonds = features["pairs"]
        require(
            np.array_equal(bonds, top.bonds()) and np.shape(recipe) == (n, 4),
            "Inconsistent response topology",
        )
        groups = mp.core.AtomPartition(features["equivalent"])
        nodes = _equivalent(features["node"], groups)
        lo, hi = np.sort(groups.indices[bonds], axis=1).T
        edges = _equivalent(features["edge"], mp.core.AtomPartition(lo * groups.n_classes + hi))
        self.node = np.column_stack((np.ones(n), nodes))
        self.i, self.j = bonds.T.copy()
        a, b = nodes[self.i, :12], nodes[self.j, :12]
        self.bond = np.column_stack(
            (
                edges,
                _product(a + b, edges),
                _product(a, b) + _product(b, a),
            )
        )

        # The serialized cosine order is (centre, lower endpoint, upper endpoint).
        # Only local triples are needed here. Remote pairs and plane paths are
        # derived by the native evaluator, never serialized by this readout.
        triples = top.angles()[:, [1, 0, 2]]
        self.c, self.l, self.r = triples[np.lexsort(triples[:, ::-1].T)].T
        edge = np.zeros((n, n, 6))
        edge[self.i, self.j] = edge[self.j, self.i] = edges
        arm = edge[self.c, self.l] + edge[self.c, self.r]
        self.angle = np.column_stack(
            (
                arm,
                _product(nodes[self.c], arm),
                _product(nodes[self.c, :12], nodes[self.l, :12] + nodes[self.r, :12]),
                edge[self.l, self.r],
            )
        )
        self._last = None

    def _references(self, atoms, w):
        """Reuse one reference prediction while switching the local and full arms."""
        length = np.asarray(w["length"], dtype=float)
        cosine = np.asarray(w["cosine"], dtype=float)
        require(
            length.shape == (3 * atoms.shape[1] + self.bond.shape[1],)
            and cosine.shape == (4 * atoms.shape[1] + self.angle.shape[1],),
            "Invalid response weights",
        )
        # Atom rows already include charges and the projected hidden state. Exact
        # snapshots detect even an in-place edit of either geometry readout.
        # Per-channel weights never enter this key because sites are evaluated anew.
        key = atoms.tobytes(), length.tobytes(), cosine.tobytes()
        previous = self._last
        if previous is not None and previous[0] == key:
            return previous[1]
        edges = np.column_stack((*_endpoints(atoms[self.i], atoms[self.j]), self.bond))
        angles = np.column_stack(
            (atoms[self.c], *_endpoints(atoms[self.l], atoms[self.r]), self.angle)
        )
        values = np.clip(edges @ length, 0.80, 2.85), np.clip(angles @ cosine, -1.0, 0.70)
        self._last = key, values
        return values

    def export(self, y, rank, w, mode):
        """Return independent JSON rows for one state and one set of response weights."""
        require(
            type(rank) is int and rank in (1, 2) and mode in _MODES,
            "Wrong motion profile",
        )
        start = 1 + WIDTHS[rank]
        width = len(w["center"])
        state = numbers(y, (len(self.node), start + width)).astype(float, copy=False)
        # The dipole and quadrupole columns of the permanent table have no role
        # in the deformation fit. Slice directly to the hidden state, skipping
        # legacy zero-padding for rank one.
        latent = (state[:, start:] - w["center"]) @ w["pcs"]
        atoms = np.column_stack((self.node, state[:, 0], 4 * latent))
        params = numbers(w[mode], (atoms.shape[1] * len(_SCALES),))
        sites = (atoms @ params.reshape(len(_SCALES), -1).T) * _SCALES
        lengths, cosines = self._references(atoms, w)
        require(
            np.isfinite(sites).all() and np.isfinite(lengths).all() and np.isfinite(cosines).all(),
            "Invalid response reference",
        )
        require(mode == "all" or not np.any(sites[:, 4:]), "Disabled interaction present")
        return dict(sites=sites.tolist(), lengths=lengths.tolist(), cosines=cosines.tolist())
