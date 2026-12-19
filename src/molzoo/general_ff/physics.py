"""Conservative coordinate basis for fitting and evaluating fixed-topology tables.

Angles are radians. All coefficients multiply an energy term without a 1/2
factor. The proper phase uses cis = 0. A centre's three out-of-plane rows
share one coefficient and each contributes one third of its energy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import molpy as mp
import numpy as np

from . import vdw
from .validation import require


@dataclass(frozen=True)
class Convention:
    mix: str
    lj14: float
    coul14: float
    orders: int
    morse: bool


INTERNAL = Convention("arithmetic", 0.5, 2 / 3, 6, True)
GAFF2 = Convention("arithmetic", 0.5, 1 / 1.2, 6, False)
OPLS = Convention("geometric", 0.5, 0.5, 4, False)
PROFILES = {"internal": INTERNAL, "gaff2": GAFF2, "opls-aa": OPLS}
SPACE = mp.Box(mp.core.Cell.undefined())


def harmonics(c, n):
    e = np.empty((*c.shape, n))
    g = np.empty_like(e)
    prev, dprev = 1.0, 0.0
    e[:, :, 0] = c
    g[:, :, 0] = 1.0
    for j in range(1, n):
        z, dz = e[:, :, j - 1], g[:, :, j - 1]
        e[:, :, j] = 2 * c * z - prev
        g[:, :, j] = 2 * (z + c * dz) - dprev
        prev, dprev = z, dz
    return e, g


def _polynomial(group, u, derivative):
    """The order of the two columns matches the linear readout."""
    values = np.stack((u * u, u), axis=-1)
    slope = np.stack((2 * u, np.ones_like(u)), axis=-1)
    return group, values, slope, -derivative


class Geometry:
    """One graph and one pose ensemble, shared across source and target potentials.

    The topology and positions are read-only for the duration of a calculation.
    All caches are local to this ensemble. In particular no values survive an
    update of the input positions between calls to evaluate or project.
    """

    def __init__(self, graph, positions):
        x = np.asarray(positions, dtype=float)
        require(
            x.ndim == 3 and x.shape[1:] == (len(graph.z), 3) and len(x) and np.isfinite(x).all(),
            "Coordinates",
        )
        self.graph = graph
        self.x = x

    @cached_property
    def bonds(self):
        return SPACE.bond_length_gradients(self.x, self.graph.bond.index)

    def radial(self, morse):
        group = self.graph.bond
        distance, derivative = self.bonds
        prior = group.seed[group.owner]
        u = distance - prior[:, 0]
        if morse:
            a = prior[:, 2]
            u = -np.expm1(-a * u) / a
            derivative = derivative * (1.0 - u * a)[..., None, None]
        return _polynomial(group, u, derivative)

    def radial_difference(self, morse, harmonic):
        """Morse minus harmonic response, up to a frame-independent energy offset."""
        force = np.zeros_like(self.x)
        energy = _accumulate(self.radial(True), morse, force)
        energy += _accumulate(self.radial(False), -harmonic, force)
        return energy, force

    @cached_property
    def angle(self):
        group = self.graph.angle
        d, derivative = SPACE.bond_angle_gradients(self.x, group.index, linear_zero=True)
        prior = group.seed[group.owner]
        # Only a linear-equilibrium term may have zero derivative at pi.
        require(np.all((d < np.pi - 1e-10) | (prior[:, 2] == 0)), "Undefined angle direction")
        return _polynomial(group, d - prior[:, 0], derivative)

    @cached_property
    def proper(self):
        group = self.graph.proper
        d, derivative = SPACE.dihedral_cosine_gradients(self.x, group.index)
        values, slope = harmonics(d, INTERNAL.orders)
        return group, values, slope, -derivative

    @cached_property
    def improper(self):
        group = self.graph.improper
        d, derivative = SPACE.dihedral_cosine_gradients(self.x, group.index)
        values = (2 / 3 * (1 - d * d))[..., None]
        slope = (-4 / 3 * d)[..., None]
        return group, values, slope, -derivative

    def basis(self, profile):
        yield self.radial(profile.morse)
        yield self.angle
        group, values, slope, force = self.proper
        n = profile.orders
        require(1 <= n <= INTERNAL.orders, "Unsupported number of harmonics")
        yield group, values[..., :n], slope[..., :n], force
        yield self.improper

    @cached_property
    def pair_geometry(self):
        i, j = self.graph.pairs.T
        v = self.x[:, i] - self.x[:, j]
        return v, mp.op.vector_lengths(v)

    def nonbonded(self, g, profile):
        """The target can reassign sigma, but must preserve the original graph."""
        require(g.pairs is self.graph.pairs, "Unrelated calibration graph")
        return pair_terms(self.x, g.pairs, *self.pair_geometry, *_pair_parameters(g, profile))

    def evaluate(self, g, coeff, profile):
        """Energy columns in native order: bond, angle, proper, improper, LJ, Coulomb."""
        nb, force = self.nonbonded(g, profile)
        parts = split(g, coeff, profile)
        constants = offsets(g, *parts, profile)
        energy = [
            _accumulate(term, part, force) + shift
            for term, part, shift in zip(self.basis(profile), parts, constants, strict=True)
        ]
        return np.column_stack([*energy, nb]), force


def _accumulate(term, part, force):
    """Add one family of forces to an existing array and return its linear energy."""
    group, value, slope, f = term
    k = part[group.owner]
    if len(k):
        df = f * np.einsum("mjc,jc->mj", slope, k)[..., None, None]
        np.add.at(
            force.transpose(1, 0, 2),
            group.index.ravel(),
            df.reshape(len(force), -1, 3).transpose(1, 0, 2),
        )
    # Match the four-harmonic layout for OPLS even when the six-term
    # basis is already cached from evaluating the internal potential.
    return np.einsum("mjc,jc->m", np.ascontiguousarray(value), k)


def basis(g, x, profile=INTERNAL):
    yield from Geometry(g, x).basis(profile)


def pairwise(x, pairs, qq, sigma, epsilon):
    i, j = pairs.T
    v = x[:, i] - x[:, j]
    return pair_terms(x, pairs, v, mp.op.vector_lengths(v), qq, sigma, epsilon)


def pair_terms(x, pairs, v, d, qq, sigma, epsilon):
    """Evaluate pair energies and analytic forces for given displacements and radii."""
    frames, atoms = x.shape[:2]
    if not len(pairs):
        return np.zeros((frames, 2)), np.zeros_like(x, dtype=float)
    require(np.all(d > 0.25), "Overlapping nonbonded atoms")
    sr = (sigma / d) ** 6
    lj = 4 * epsilon * (sr * sr - sr)
    e = vdw.COULOMB * qq / d
    f = (e + 24 * epsilon * sr * (2 * sr - 1)) / (d * d)
    pair = f[..., None] * v
    # Disjoint frame offsets let each axis use two reductions for the ensemble.
    # Within every bin the contributions arrive in exactly the single-frame order.
    offset = np.arange(frames)[:, None] * atoms
    i, j = ((offset + ids).ravel() for ids in pairs.T)
    n = atoms * frames
    force = np.empty((n, 3))
    for axis in range(3):
        q = pair[..., axis].ravel()
        force[:, axis] = np.bincount(i, q, n) - np.bincount(j, q, n)
    return np.column_stack([lj.sum(1), e.sum(1)]), force.reshape(x.shape)


def _pair_parameters(g, profile):
    i, j = g.pairs.T
    sigma = vdw.mix(g.sigma[i], g.sigma[j], profile.mix)
    qq = g.charge[i] * g.charge[j] * np.where(g.onefour, profile.coul14, 1)
    eps = np.sqrt(g.well[i] * g.well[j]) * np.where(g.onefour, profile.lj14, 1)
    return qq, sigma, eps


def nonbonded(g, x, profile=INTERNAL):
    return pairwise(x, g.pairs, *_pair_parameters(g, profile))


def split(g, coeff, profile=INTERNAL):
    a = np.asarray(coeff, dtype=float)
    arrays = []
    for count, width in zip(g.counts, (2, 2, profile.orders, 1), strict=True):
        n = count * width
        arrays.append(a[:n].reshape(count, width))
        a = a[n:]
    require(len(a) == 0, "Unrecognized coefficient count")
    return arrays


def equilibrium(group, c, morse):
    k = c[:, 0]
    require(np.all(k > 0), "Nonpositive stiffness")
    delta = -c[:, 1] / (2 * k)
    if morse:
        a = group.seed[:, 2]
        b = 1 - a * delta
        require(np.all(b > 0), "No minimum in Morse well")
        return group.seed[:, 0] - np.log(b) / a, k * b * b / (a * a)
    return group.seed[:, 0] + delta, k


def offsets(g, b, a, t, im, profile):
    result = [
        float(np.sum(c[:, 1] ** 2 / (4 * c[:, 0]) * np.bincount(m.owner, minlength=len(c))))
        for m, c in ((g.bond, b), (g.angle, a))
    ]
    if profile == OPLS:
        result.append(float((t[g.proper.owner] * np.array([1.0, -1.0, 1.0, -1.0])).sum()))
    else:
        result.append(float(np.abs(t[g.proper.owner]).sum()))
    result.append(0.0)
    return np.array(result)


def evaluate(g, x, coeff, profile=INTERNAL):
    """Return per-frame energy components and Cartesian forces."""
    return Geometry(g, x).evaluate(g, coeff, profile)


def width(g, profile):
    b, a, t, i = g.counts
    return 2 * (b + a) + profile.orders * t + i


def workspace_bytes_per_frame(g):
    """Estimate peak geometry and force scratch, excluding coefficient matrices.

    Symmetry reduces the number of columns but leaves every physical path in
    the geometry. Count float64 values and int64 indices in eight-byte units.
    """
    atoms, pairs = len(g.z), len(g.pairs)
    # Coordinate and force rows, pair displacements and distances, bond cache.
    cached = 8 * atoms + 4 * pairs + 7 * len(g.bond.index)
    # Pair energies, forces, scatter indices and two per-atom reductions.
    temporary = 12 * pairs + 8 * atoms
    groups = g.bond, g.angle, g.proper, g.improper
    for group, columns in zip(groups, (2, 2, INTERNAL.orders, 1), strict=True):
        paths, arity = group.index.shape
        derivatives = paths * arity * 3
        cached += derivatives + 2 * paths * columns  # values and slopes
        # Tied paths can hold the gradient, stable gather and reduced result.
        copies = 3 if paths > group.count else 1
        temporary = max(temporary, copies * derivatives * columns)
    return 8 * (cached + temporary)


def fill_design(geometry, profile, energy, force):
    """Scatter the linear basis into zeroed buffers, reducing tied paths in order."""
    frames, cols = energy.shape
    start = 0
    for group, value, slope, f in geometry.basis(profile):
        if not group.count:
            continue
        n = value.shape[-1]
        idx = start + n * group.owner[:, None] + np.arange(n)
        ids = (group.index[:, :, None] * cols + idx[:, None, :]).ravel()
        gradient = (f[:, :, :, None, :] * slope[:, :, None, :, None]).reshape(frames, -1, 3)
        # Without ties both the coefficient and (atom, coefficient) indices are unique.
        if len(group.owner) == group.count:
            energy[:, idx.ravel()] = value.reshape(frames, -1)
            ix = ids
        else:
            np.add.at(energy.T, idx.ravel(), value.reshape(frames, -1).T)
            order = np.argsort(ids, kind="stable")
            change = np.r_[0, 1 + np.flatnonzero(np.diff(ids[order]))]
            ix = ids[order[change]]
            gradient = np.add.reduceat(gradient[:, order], change, axis=1)
        force.transpose(1, 3, 0, 2)[ix // cols, ix % cols] = gradient.transpose(1, 0, 2)
        start += group.count * n
    require(start == cols, "Incomplete design")


def design(g, x, profile=INTERNAL, *, storage=None):
    """Derivative design in term order. No arbitrary offset columns are needed."""
    poses = Geometry(g, x)
    cols = width(g, profile)
    energy = np.zeros((len(poses.x), cols))
    if storage is None:
        force = np.zeros((*poses.x.shape, cols))
    else:
        require(
            storage.shape == (*poses.x.shape, cols + 1) and storage.dtype == np.float64,
            "Workspace shape",
        )
        force = storage[..., :cols]
        storage.fill(0)
    fill_design(poses, profile, energy, force)
    return energy, force


def prior(g):
    bond, angle = [np.column_stack([m.seed[:, 1], np.zeros(m.count)]) for m in (g.bond, g.angle)]
    return np.concatenate([x.ravel() for x in (bond, angle, g.proper.seed, g.improper.seed)])


def label_quality(x, f):
    centered, _ = mp.op.center_points(np.asarray(x, dtype=float))
    force = np.asarray(f, dtype=float)
    require(
        centered.ndim == 3 and force.shape == centered.shape, "Expected paired Cartesian forces"
    )
    net, torque = mp.op.force_resultants(centered, force)
    return (mp.op.vector_lengths(net) <= 3.0) & (mp.op.vector_lengths(torque) <= 20.0)


def centered(v):
    return v - v.mean(0, keepdims=True)
