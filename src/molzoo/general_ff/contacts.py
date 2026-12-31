"""Nonperiodic intermolecular energy and optional forces for frozen molecules.

The pair sum is complete, with no neighbor cutoff. Bound working memory by
traversing a lower triangular grid of atom blocks. MolPy supplies distances and
displacements. Neither potential branch invokes a model or a LAMMPS renderer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import molpy as mp
import numpy as np

from . import render
from .validation import require

# The three settings apply to heavy/heavy, hydrogen/heavy and hydrogen/hydrogen.
SHORT = ((0.84, 4.0), (0.78, 2.5), (0.78, 1.5))
COULOMB = mp.core.constants.COULOMB_REAL
BLOCK_SIZE = 128


def _compressed(u, b, k):
    """C² continuation at r/σ = b. Return V/ε and -r(dV/dr)/ε."""
    a = b**-6
    v = 4 * a * (a - 1)
    g = 24 * a * (2 * a - 1)
    slope = 144 * a * (4 * a - 1) - k * g
    t = np.log(b / u)
    e = np.expm1(k * t)
    correction = (g * e + slope * (t * (1 + e) - e / k)) / k
    return v + correction, (g + slope * t) * (1 + e)


def radial(r, sigma, epsilon, option):
    """Return LJ energy and r times the outward force in kcal/mol for one pair."""
    u = r / sigma
    if option is None or u >= option[0]:
        p = u**-6
        return epsilon * 4 * p * (p - 1), epsilon * 24 * p * (2 * p - 1)
    v, g = _compressed(u, *option)
    return float(epsilon * v), float(epsilon * g)


def _bind(table, poses):
    if not isinstance(table, render.PreparedTable):
        table = render.PreparedTable(table)
    require(
        table.profile == "internal" and len(poses["instances"]) >= 2,
        "Use an internal table and at least two molecular instances",
    )
    molecules, points, _ = table.bind(poses, native_box=False)
    return molecules, points


@dataclass(frozen=True, slots=True)
class _Cluster:
    xyz: np.ndarray
    owner: np.ndarray
    hydrogen: np.ndarray
    charge: np.ndarray
    sigma: np.ndarray
    epsilon: np.ndarray

    @classmethod
    def bind(cls, table, poses):
        molecules, points = _bind(table, poses)
        z = [m.geometry.z for m in molecules]
        return cls(
            points,
            np.repeat(np.arange(len(molecules)), [len(v) for v in z]),
            np.concatenate(z) == 1,
            np.concatenate([m.charge for m in molecules]),
            np.concatenate([m.sigma for m in molecules]),
            np.concatenate([m.epsilon for m in molecules]),
        )

    @classmethod
    def from_groups(cls, groups):
        lengths = list(map(len, groups))
        require(len(lengths) >= 2 and min(lengths) > 0, "Need at least two molecules")
        x, z, q, sig, eps = zip(*(atom for group in groups for atom in group), strict=True)
        xyz = np.asarray(x, dtype=float)
        parameters = np.asarray((q, sig, eps), dtype=float)
        require(
            xyz.shape == (len(z), 3)
            and np.isfinite(xyz).all()
            and parameters.shape == (3, len(z))
            and np.isfinite(parameters).all()
            and (parameters[1:] > 0).all(),
            "Invalid atoms",
        )
        return cls(xyz, np.repeat(np.arange(len(groups)), lengths), np.asarray(z) == 1, *parameters)


def atoms(table, poses):
    """Bind and validate a table, returning per-molecule inputs for compute()."""
    molecules, points = _bind(table, poses)
    groups = []
    first = 0
    for m in molecules:
        last = first + len(m.geometry.z)
        groups.append(
            list(
                zip(
                    points[first:last].tolist(),
                    m.geometry.z,
                    m.charge,
                    m.sigma,
                    m.epsilon,
                    strict=True,
                )
            )
        )
        first = last
    return groups


def _tile(a, i, j, settings, space, force):
    """Reduce the rectangle (i, j), counting only pairs with owner_i > owner_j."""
    if force is None:
        r = space.pairwise_distances(a.xyz[i], a.xyz[j])
    else:
        # The MolPy displacement is x_j - x_i. The row force has the opposite sign.
        delta = space.pairwise_delta(a.xyz[i], a.xyz[j])
        r = mp.op.vector_lengths(delta)
    require(np.isfinite(r).all(), "Nonfinite pair distance")
    count = r.size
    if a.owner[i.start] <= a.owner[j.stop - 1]:
        excluded = a.owner[i, None] <= a.owner[None, j]
        count -= np.count_nonzero(excluded)
        # All potentials and their radial gradients vanish in this limit.
        r[excluded] = np.inf
    shortest = float(r.min())
    require(shortest > 0.25, "Intermolecular overlap")

    sigma = 0.5 * (a.sigma[i, None] + a.sigma[None, j])
    epsilon = np.sqrt(a.epsilon[i, None] * a.epsilon[None, j])
    el = COULOMB * a.charge[i, None] * a.charge[None, j] / r
    u = r / sigma
    p = u**-6
    lj = 4 * p * (p - 1)
    if force is not None:
        g = 24 * p * (2 * p - 1)
    modified = 0
    if settings is not None and u.min() <= max(s[0] for s in settings):
        kind = a.hydrogen[i, None].astype(np.int8) + a.hydrogen[None, j]
        for k, (b, rate) in enumerate(settings):
            # Compare in distance units. At the exact join, division by
            # sigma can round one ulp below b and inflate modified_pairs.
            mask = (kind == k) & (r < b * sigma)
            n = np.count_nonzero(mask)
            if n:
                modified += n
                adj, slope = _compressed(u[mask], b, rate)
                lj[mask] = adj
                if force is not None:
                    g[mask] = slope
    if force is not None:
        delta *= ((el + epsilon * g) / r**2)[..., None]
        force[i] -= delta.sum(axis=1)
        force[j] += delta.sum(axis=0)
    # Use extended precision within a block so nearly cancelling Coulomb
    # contributions are not repeatedly rounded in a long float64 addition.
    return (
        count,
        modified,
        shortest,
        float(el.sum(dtype=np.longdouble)),
        float((epsilon * lj).sum(dtype=np.longdouble)),
    )


def _reduce(a, settings, forces, block_size):
    require(type(block_size) is int and block_size > 0, "Invalid block size")
    if settings is not None:
        require(
            len(settings) == 3 and all(math.isfinite(b + k) and min(b, k) > 0 for b, k in settings),
            "Invalid short-range options",
        )
    space = mp.Box(mp.core.Cell.undefined())
    force = np.zeros_like(a.xyz) if forces else None
    shortest = math.inf
    modified = count = 0
    coulomb, vdw = [], []
    n = len(a.xyz)
    for start in range(0, n, block_size):
        i = slice(start, min(start + block_size, n))
        ce, ve = [], []
        for left in range(0, start + 1, block_size):
            j = slice(left, min(left + block_size, n))
            if a.owner[i.stop - 1] == a.owner[left]:
                continue
            size, changes, minimum, el, lj = _tile(a, i, j, settings, space, force)
            shortest = min(shortest, minimum)
            modified += changes
            count += size
            ce.append(el)
            ve.append(lj)
        coulomb.append(math.fsum(ce))
        vdw.append(math.fsum(ve))
    q, v = math.fsum(coulomb), math.fsum(vdw)
    result = dict(
        molecules=int(a.owner[-1]) + 1,
        atom_pairs=int(count),
        modified_pairs=int(modified),
        minimum_A=shortest,
        coulomb_kcal=q,
        vdw_kcal=v,
        interaction_kcal=q + v,
    )
    if force is not None:
        result["forces_kcal_per_A"] = force.tolist()
    return result


def compute(groups, settings=SHORT, *, forces=True, block_size=BLOCK_SIZE):
    """Evaluate pre-bound groups of (position, Z, q, σ, ε) rows."""
    return _reduce(_Cluster.from_groups(groups), settings, forces, block_size)


def evaluate(table, poses, core, forces=False, *, block_size=BLOCK_SIZE):
    """Compute nonperiodic intermolecular contacts using a table or PreparedTable."""
    require(core in ("lj", "inner"), "Unknown core")
    cluster = _Cluster.bind(table, poses)
    result = _reduce(cluster, SHORT if core == "inner" else None, forces, block_size)
    return dict(core=core, intermolecular_only=True, **result)
