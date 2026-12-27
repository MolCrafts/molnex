"""Smooth internal dipole response with fixed coefficients. All distances in angstrom."""

from __future__ import annotations

from dataclasses import dataclass

import molpy as mp
import numpy as np

from conformers import bound, capacity
from deformation import shape
from field_response.common import require
from nonbonded.identity import digest, read
from reference import DEBYE

SHAPE = "fda83db3701dded69423782d5d40ce3d541878508cf396ed5851a16100fa71ab"
# Producer IDs in the signed 125 and 131 artifacts. New fits hash their live sources.
SHAPE_125 = "c38486176687893b47963a3469634c56d2b8f89842c5db396c17a8dc9d150ecc"
INPUTS_125 = "74843d3dc36daf1b1e4f6763be61e6b2fc1e4c5d3f77ce4295bd73e5a61ee284"
BASIS_125 = "f68601855d18ac93e2f25a2dc7f8588d959db3bfedcee4dffaa5592eb7ac231e"
# A block is a scalar function per bond, angle, center or atom pair.
SCALES = dict(stretch=0.5, bend=0.25, tilt=0.15, plane=0.5, third=1.5, remote=1.5, offset=0.02)
WINDOW = 0.20
ANGLE = 0.35
SOFT2 = 0.75**2


@dataclass(frozen=True)
class Design:
    kind: str
    ids: np.ndarray
    features: np.ndarray
    vectors: np.ndarray


def geometry(root):
    f = root / "records"
    header = read(f / "shape.json", SHAPE)
    require(
        header["source"] == SHAPE_125
        and header["inputs"] == INPUTS_125
        and header["arrays"] == digest(f / "shape.npz"),
        "Different reference model",
    )
    with np.load(f / "shape.npz", allow_pickle=False) as p:
        return dict(p)


def unit(v):
    try:
        return mp.op.normalize_vectors(np.asarray(v, dtype=float), min_length=1.0e-7)
    except ValueError as exc:
        raise ValueError("Coincident references or invalid coordinates") from exc


def soften(x, r):
    return x / np.sqrt(1 + (x / r) ** 2)


def plane_projection(x, planes):
    """Scale the area vector by its signed centroid projection, including zero area."""
    arms = x[:, planes[:, 1:]] - x[:, planes[:, :1]]
    normal, center = mp.op.pyramidal_geometry(np.asarray(arms, dtype=float), min_length=1.0e-7)
    # Twice the maximum area of a triangle on the unit sphere is sqrt(6.75).
    normal /= np.sqrt(6.75)
    return normal * np.sum(center * normal, axis=-1, keepdims=True)


def base(g, x):
    ez, ex = capacity.local(x, g.axes)
    moment = ex * g.coeff[:, 0, None] + ez * g.coeff[:, 1, None]
    return bound.dipole(x, g.q, moment)


def terms(g, x, w):
    t = shape.features(g, w)
    h = t.node
    length, angle = shape.predict(t, w)
    i, j = t.bonds.T
    u, d = unit(x[:, j] - x[:, i])
    strength = h[j] - h[i]
    yield Design("stretch", t.bonds, strength, u * soften(d - length, WINDOW)[..., None])
    i, j, k = t.angles.T
    a, _ = unit(x[:, j] - x[:, i])
    b, _ = unit(x[:, k] - x[:, i])
    dc = soften(np.sum(a * b, axis=-1) - angle, ANGLE)[..., None]
    yield Design("bend", t.angles, h[i], dc * (a + b))
    yield Design("tilt", t.angles, h[j] - h[k], dc * (a - b))
    yield Design("plane", t.planes, h[t.planes[:, 0]], plane_projection(x, t.planes))
    for kind, ids in (("third", t.three), ("remote", t.separated)):
        i, j = ids.T
        r = x[:, i] - x[:, j]
        v = r / (SOFT2 + np.sum(r * r, axis=2, keepdims=True)) ** 1.5
        # q_j * alpha_i E_ij and q_i * alpha_j E_ji, summed for total molecular dipole.
        yield Design(kind, ids, g.q[j, None] * h[i] - g.q[i, None] * h[j], v)
    yield Design("offset", t.bonds, strength, u)


def design(g, x, w):
    outputs = []
    for kind, part in zip(SCALES, terms(g, x, w), strict=True):
        require(kind == part.kind, "Column order")
        outputs.append(
            np.einsum("fnd,nk->fdk", part.vectors, part.features, optimize=True) * SCALES[kind]
        )
    return np.concatenate(outputs, axis=-1) * DEBYE


def align(x, mask):
    """Right-multiply by proper rotations to the first conformation; fallback for a linear core."""
    if not mask.any():
        require(mask.size > 0, "Empty alignment")
        mask = np.ones_like(mask, dtype=bool)
    sub = np.asarray(x[:, mask], dtype=float)
    fits = [mp.op.superpose(frame, sub[0]) for frame in sub]
    if not mask.all() and any(f.singular_values[1] < 1e-8 for f in fits):
        return align(x, np.ones_like(mask, dtype=bool))
    op = np.stack([fit.rotation.T for fit in fits])
    op[0] = np.eye(3)
    require(np.max(abs(np.linalg.det(op) - 1.0)) < 1e-9, "Improper alignment")
    return op


def rotate(x, ops):
    return np.einsum("fij,fi...->fj...", ops, x)


def differences(x, ops):
    return rotate(x[1:], ops[1:]) - x[0]
