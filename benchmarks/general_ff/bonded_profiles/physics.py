"""Conservative coordinate basis for fitting and evaluating fixed-topology tables.

Angles are radians. All coefficients multiply an energy term without a 1/2
factor. The proper phase uses cis = 0. A centre's three out-of-plane rows
share one coefficient and each contributes one third of its energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import molpy as mp
import numpy as np

from bonded_profiles import vdw
from field_response.common import require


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


def basis(g, x, profile=INTERNAL):
    for family in ("bond", "angle", "proper", "improper"):
        group = getattr(g, family)
        if family == "bond":
            d, derivative = SPACE.bond_length_gradients(x, group.index)
        elif family == "angle":
            # Only a linear-equilibrium term may use a zero derivative at π.
            # The seed check below rejects a nonzero energy slope there.
            d, derivative = SPACE.bond_angle_gradients(x, group.index, linear_zero=True)
        else:
            d, derivative = SPACE.dihedral_cosine_gradients(x, group.index)
        if family in ("bond", "angle"):
            prior = group.seed[group.owner]
            u = d - prior[:, 0]
            if family == "bond" and profile.morse:
                a = prior[:, 2]
                u = -np.expm1(-a * u) / a
                derivative *= (1.0 - u * a)[..., None, None]
            if family == "angle":
                require(
                    np.all((d < np.pi - 1e-10) | (prior[:, 2] == 0)),
                    "Undefined angle direction",
                )
            values = np.stack((u * u, u), axis=-1)
            slope = np.stack((2 * u, np.ones_like(u)), axis=-1)
        elif family == "proper":
            values, slope = harmonics(d, profile.orders)
        else:
            values = (2 / 3 * (1 - d * d))[..., None]
            slope = (-4 / 3 * d)[..., None]
        yield group, values, slope, -derivative


def pairwise(x, pairs, qq, sigma, epsilon):
    i, j = pairs.T
    v = x[:, i] - x[:, j]
    return pair_terms(x, pairs, v, mp.op.vector_lengths(v), qq, sigma, epsilon)


def pair_terms(x, pairs, v, d, qq, sigma, epsilon):
    """Evaluate pair energies and analytic forces for given displacements and radii."""
    i, j = pairs.T
    require(np.all(d > 0.25), "Overlapping nonbonded atoms")
    sr = (sigma / d) ** 6
    lj = 4 * epsilon * (sr * sr - sr)
    e = vdw.COULOMB * qq / d
    f = (e + 24 * epsilon * sr * (2 * sr - 1)) / (d * d)
    pair = f[..., None] * v
    force = np.zeros_like(x, dtype=float)
    # With many frames and pairs, bincount avoids Python loops over contacts.
    for m in range(len(x)):
        for axis in range(3):
            q = pair[m, :, axis]
            force[m, :, axis] = np.bincount(i, q, len(x[m])) - np.bincount(j, q, len(x[m]))
    return np.column_stack([lj.sum(1), e.sum(1)]), force


def nonbonded(g, x, profile=INTERNAL):
    i, j = g.pairs.T
    sigma = vdw.mix(g.sigma[i], g.sigma[j], profile.mix)
    qq = g.charge[i] * g.charge[j] * np.where(g.onefour, profile.coul14, 1)
    eps = np.sqrt(g.well[i] * g.well[j]) * np.where(g.onefour, profile.lj14, 1)
    return pairwise(x, g.pairs, qq, sigma, eps)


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
    """Energy columns in native order: bond, angle, proper, improper, LJ, Coulomb."""
    x = np.asarray(x, dtype=float)
    require(x.shape == (len(x), len(g.z), 3) and np.isfinite(x).all(), "Coordinates")
    nb, force = nonbonded(g, x, profile)
    c = split(g, coeff, profile)
    constants = offsets(g, *c, profile)
    energies = []
    for (group, value, slope, f), part, shift in zip(
        basis(g, x, profile), c, constants, strict=True
    ):
        k = part[group.owner]
        energies.append(np.einsum("mjc,jc->m", value, k) + shift)
        df = f * np.einsum("mjc,jc->mj", slope, k)[..., None, None]
        if len(k):
            np.add.at(
                force.transpose(1, 0, 2),
                group.index.ravel(),
                df.reshape(len(x), -1, 3).transpose(1, 0, 2),
            )
    return np.column_stack([*energies, nb]), force


def design(g, x, profile=INTERNAL, *, storage=None):
    """Derivative design in term order. No arbitrary offset columns are needed."""
    x = np.asarray(x, dtype=float)
    b, a, t, i = g.counts
    width = 2 * (b + a) + profile.orders * t + i
    energy = np.zeros((len(x), width))
    if storage is None:
        force = np.zeros((*x.shape, width))
    else:
        require(
            storage.shape == (*x.shape, width + 1) and storage.dtype == np.float64,
            "Workspace shape",
        )
        force = storage[..., :width]
        storage.fill(0)
    start = 0
    for group, value, slope, f in basis(g, x, profile):
        n = value.shape[-1]
        if group.count:
            idx = start + n * group.owner[:, None] + np.arange(n)
            np.add.at(energy.T, idx.ravel(), value.reshape(len(x), -1).T)
            # Conflicts only occur for graph-tied rows at equivalent atom sites.
            # Write the common unique pairs once, then reduce the repeated ones.
            ids = (group.index[:, :, None] * width + idx[:, None, :]).ravel()
            order = np.argsort(ids, kind="stable")
            change = np.r_[0, 1 + np.where(np.diff(ids[order]))[0]]
            ix = ids[order[change]]
            grad = (f[:, :, :, None, :] * slope[:, :, None, :, None]).reshape(len(x), -1, 3)
            df = np.add.reduceat(grad[:, order], change, axis=1)
            force.transpose(1, 3, 0, 2)[ix // width, ix % width] = df.transpose(1, 0, 2)
        start += group.count * n
    require(start == width, "Incomplete design")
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
