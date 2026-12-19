"""Typed paths and tied parameter rows. No coordinates enter this module."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import molpy as mp
import numpy as np

from bonded_profiles import vdw
from chemistry import HYBRID, Perception, node_features
from field_response.common import require

LJ_DIGEST = "85dbda9554cb3b659afdc8dc9bbac4751c2836e93c746ee69b704a4b27880603"
# Starting distances and local quadratic coefficients for a limited graph prototype.
# Unknown pairs start from the sum of the two covalent radii.
SINGLE = {
    (1, 1): 0.75,
    (1, 5): 1.19,
    (1, 6): 1.092,
    (1, 7): 1.013,
    (1, 8): 0.964,
    (1, 9): 0.92,
    (1, 14): 1.49,
    (1, 15): 1.42,
    (1, 16): 1.345,
    (1, 17): 1.28,
    (1, 35): 1.42,
    (1, 53): 1.61,
    (5, 6): 1.56,
    (5, 8): 1.38,
    (6, 6): 1.526,
    (6, 7): 1.467,
    (6, 8): 1.427,
    (6, 9): 1.361,
    (6, 14): 1.88,
    (6, 15): 1.84,
    (6, 16): 1.815,
    (6, 17): 1.775,
    (6, 35): 1.93,
    (6, 53): 2.13,
    (7, 7): 1.435,
    (7, 8): 1.423,
    (7, 15): 1.68,
    (7, 16): 1.65,
    (8, 8): 1.46,
    (8, 14): 1.635,
    (8, 15): 1.61,
    (8, 16): 1.59,
    (14, 14): 2.34,
    (15, 16): 2.04,
    (16, 16): 2.04,
}
MULTIPLE = {
    (6, 6): 1.337,
    (6, 7): 1.285,
    (6, 8): 1.224,
    (6, 16): 1.66,
    (7, 7): 1.25,
    (7, 8): 1.22,
    (8, 15): 1.48,
    (8, 16): 1.44,
}
AROMATIC = {
    (6, 6): 1.395,
    (6, 7): 1.36,
    (6, 8): 1.37,
    (7, 7): 1.35,
    (7, 8): 1.35,
    (6, 16): 1.726,
    (7, 16): 1.65,
}
TRIPLE = {(6, 6): 1.205, (6, 7): 1.159, (7, 7): 1.10}
SP, SP2, SP3 = HYBRID.Sp, HYBRID.Sp2, HYBRID.Sp3


def domain(mol):
    """Deployment domain, shared with the label-blind training census."""
    if not 2 <= mol.n_atoms <= 80:
        return "size"
    topology = mol.topology()
    for i, a in enumerate(mol.atoms):
        if a.get("formal_charge", 0):
            return "formal_charges"
        if a.get("isotope", 0):
            return "isotope"
        degree = topology.degree(i)
        if degree > 4 or (a["atomic_number"] == 1 and degree != 1):
            return "degree"
    if any(b.get("bond_type") not in (1, 2, 3, 4) for b in mol.bonds):
        return "bond_order"
    return None


def bond_seed(info, i, j, order, conjugated):
    z = tuple(sorted((info.z[i], info.z[j])))
    # The fitted seed uses tabulated radii to 0.01 Å. Remove storage noise
    # before computing the inverse-square force constant in float64.
    rc = sum(round(mp.Element.by_number(t).covalent, 2) for t in z)
    base = SINGLE.get(z, rc)
    if order == 1:
        if z[0] == 1:
            if z == (1, 6):
                h = info.hybrid[j if info.z[j] == 6 else i]
                base -= {SP: 0.03, SP2: 0.01}.get(h, 0)
            k = {6: 350, 7: 415, 8: 510, 16: 290}.get(z[1], 320)
        else:
            if conjugated:
                base -= 0.070 if z in ((6, 7), (6, 8), (7, 7)) else 0.048
            k = 330 * (1.50 / base) ** 2 * (1.14 if conjugated else 1.0)
    elif order == 1.5:
        base = AROMATIC.get(z, base - 0.10)
        k = 465 * (1.395 / base) ** 2
    elif order == 2.0:
        base = MULTIPLE.get(z, base - 0.16)
        k = 616 * (1.333 / base) ** 2
    else:
        base = TRIPLE.get(z, base - 0.29)
        k = 985.0
    a = (2.06 if z[0] == 1 else 1.83) * min(1.12, 1.5 / base)
    return base, float(np.clip(k, 120, 1050)), a


def bend_seed(info, j, ring, heavy):
    if info.hybrid[j] == SP:
        return np.pi, 68.0, 0.0
    planar = info.hybrid[j] == SP2
    t = 120.0 if planar else 109.47
    z = info.z[j]
    if z in (8, 16) and info.top.degree(j) == 2:
        t = 108.5 if z == 8 else 101.0
    if ring in (3, 4, 5):
        t = {3: 60.0, 4: 90.0, 5: 108.0}[ring]
    elif not ring:
        if planar:
            for size in [3, 4, 5]:
                if size in info.sizes[j]:
                    t = 90.0 + 180.0 / size
                    break
        elif 3 in info.sizes[j]:
            t = 116.0
    k = (64.0 if planar else 57.0) if heavy else (46.0 if planar else 38.0)
    if ring in (3, 4):
        k = 60.0
    return np.deg2rad(t), k, np.deg2rad(18.0)


def torsion_seed(order, conj, sp3, count):
    a = np.zeros(6)
    if order == 2.0:
        a[1] = -26.0 / count
    elif order == 1.5:
        a[1] = -12.0 / count
    elif conj:
        a[1] = -2.6 / count
    elif sp3:
        a[2] = 1.1 / count
    return a


def ring_flags(size):
    return [float(size == i) for i in (3, 4, 5, 6)]


def matrix(v, n, dtype=int):
    return np.asarray(v, dtype=dtype).reshape(-1, n)


@dataclass
class PathSet:
    # index/owner operate on the explicit MD atoms. inputs refer to unique graph rows.
    index: np.ndarray
    owner: np.ndarray
    inputs: np.ndarray
    attr: np.ndarray
    seed: np.ndarray

    @property
    def count(self):
        return len(self.seed)


@dataclass
class Graph:
    z: np.ndarray
    types: np.ndarray
    charge: np.ndarray
    sigma: np.ndarray
    well: np.ndarray
    pairs: np.ndarray
    onefour: np.ndarray
    vertex: np.ndarray
    ranks: np.ndarray
    bond: PathSet
    angle: PathSet
    proper: PathSet
    improper: PathSet

    @property
    def counts(self):
        return tuple(getattr(self, k).count for k in ("bond", "angle", "proper", "improper"))

    @property
    def width(self):
        b, a, t, i = self.counts
        return 2 * (b + a) + 6 * t + i

    def inputs(self):
        return (
            self.vertex,
            self.bond.inputs,
            self.bond.attr,
            self.bond.seed,
            self.angle.inputs,
            self.angle.attr,
            self.angle.seed,
            self.proper.inputs,
            self.proper.attr,
            self.proper.seed,
            self.improper.inputs,
            self.improper.seed,
        )


class Paths:
    def __init__(self):
        self.indices = []
        self.owner = []
        self.codes = {}
        self.inputs = []
        self.attr = []
        self.seed = []

    def add(self, index, code, inputs, attr, prior):
        if code not in self.codes:
            self.codes[code] = len(self.codes)
            self.inputs.append(inputs)
            self.attr.append(attr)
            self.seed.append(prior)
        self.indices.append(index)
        self.owner.append(self.codes[code])
        return self.codes[code]

    def result(self, n, m, p, s):
        return PathSet(
            matrix(self.indices, n),
            np.asarray(self.owner, int),
            matrix(self.inputs, m),
            matrix(self.attr, p, float),
            matrix(self.seed, s, float),
        )


def paths(info, ranks):
    z = info.z
    edges, chemistry = {}, {}
    bonds, angles, propers, impropers = [Paths() for _ in range(4)]
    cycles = info.ring_paths
    for (i, j), order, conjugated in zip(
        info.pairs.tolist(), info.orders, info.conjugated, strict=True
    ):
        ring = cycles.get((i, j), 0)
        seed = bond_seed(info, i, j, order, conjugated)
        code = (*sorted([ranks[i], ranks[j]]), order, ring, conjugated)
        attr = [
            *(order == v for v in (1, 1.5, 2, 3)),
            conjugated,
            bool(ring),
            *ring_flags(ring),
            seed[0] - 1.35,
            seed[1] / 500.0,
            seed[2] / 2.0,
        ]
        idx = bonds.add((i, j), code, (ranks[i], ranks[j]), attr, seed)
        edges[i, j] = edges[j, i] = idx
        chemistry[i, j] = chemistry[j, i] = (order, conjugated)
    for i, j, k in sorted(info.top.angles().tolist(), key=lambda p: (p[1], p[0], p[2])):
        left, right = edges[i, j], edges[j, k]
        ring = cycles.get((i, j, k), 0)
        seed = bend_seed(info, j, ring, min(z[i], z[k]) > 1)
        code = (ranks[j], *sorted([left, right]), ring)
        attr = [*ring_flags(ring), seed[0] - 1.91, seed[1] / 60.0, float(seed[2] > 0)]
        angles.add((i, j, k), code, (ranks[j], left, right), attr, seed)
    for j, *adj in info.top.impropers().tolist():
        if info.hybrid[j] == SP2:
            adj_edges = tuple(sorted(edges[j, k] for k in adj))
            inputs = (ranks[j], *adj_edges)
            for shift in range(3):
                i, k, l = adj[shift:] + adj[:shift]
                impropers.add((i, j, k, l), inputs, inputs, [1.0], [3.5 if z[j] == 6 else 1.5])
    dihedrals = info.top.dihedrals().tolist()
    multiplicity = Counter((j, k) for _, j, k, _ in dihedrals)
    for i, j, k, l in dihedrals:
        if SP in (info.hybrid[j], info.hybrid[k]):
            continue
        order, conj = chemistry[j, k]
        count = multiplicity[j, k]
        key = (i, j, k, l)
        left, mid, right = edges[i, j], edges[j, k], edges[k, l]
        ring = cycles.get(key, 0)
        inputs = (ranks[i], ranks[l], left, mid, right)
        code = (mid, *sorted([(ranks[i], left), (ranks[l], right)]), ring)
        sp3 = info.hybrid[j] == info.hybrid[k] == SP3
        seed = torsion_seed(order, conj, sp3, count)
        attr = [*ring_flags(ring), count / 9.0, order / 2.0, conj, sp3]
        propers.add(key, code, inputs, attr, seed)
    return (
        bonds.result(2, 2, 13, 3),
        angles.result(3, 3, 7, 3),
        propers.result(4, 5, 8, 6),
        impropers.result(4, 4, 1, 1),
    )


def build(mol, state, lj):
    require(domain(mol) is None, "Outside valence domain")
    info = Perception(mol)
    z = np.asarray(info.z, dtype=int)
    require(
        state.shape == (len(z), 513) and np.isfinite(state).all() and abs(state[:, 0].sum()) < 1e-8,
        "Invalid prior",
    )
    types = vdw.assign(mol)
    s, e = lj[types].T
    groups = mp.core.AtomPartition(mp.perceive.perceive_chemical_classes(mol))
    rank = groups.indices
    attr = np.column_stack([node_features(mol), state])
    v = (groups.membership_matrix().T @ attr) / groups.counts[:, None]
    pairs, one_four = info.top.nonbonded_pairs()
    return Graph(
        z, types, state[:, 0], s, e, pairs.astype(int), one_four, v, rank, *paths(info, rank)
    )
