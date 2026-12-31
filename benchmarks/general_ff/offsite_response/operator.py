"""Static polarizability readout with two equivalent sites normal to a rigid water plane."""

from __future__ import annotations

from copy import deepcopy

import molpy as mp
import numpy as np
import torch

from field_response.common import require
from local_readout import physics

SPEC = "24f5737e9c197daa37201cbbac7bd1cbfad782d45d829a14d9d95b5d8d805147"
MODEL = "aa1c474972a725e092c306ff4c9a8c523f536e34fdb7eecd08eab455555e01ca"
SEEDS = (104137, 104138, 104139, 104140)
SHELLS = (2.85, 3.15, 3.65, 5.50)
WIDTH = 0.45
SHIFT = -0.25
LOW = (0.10, 0.03, 0.01, 0.08)
HIGH = (2.50, 1.0, 0.9, 0.65)


def positions(x):
    xyz = np.asarray(x, float)
    require(xyz.shape[-2:] == (3, 3), "Water coordinates must be in OHH order")
    try:
        # Apply the direction cutoff to the full difference of the two
        # unit O-H vectors. Exchanging H1 and H2 exchanges the sites.
        u, _ = mp.op.normalize_vectors(xyz[..., 1:, :] - xyz[..., :1, :])
        z, _ = mp.op.normalize_vectors(u.sum(-2))
        y, _ = mp.op.normalize_vectors(mp.op.cross_products(z, u[..., 0, :] - u[..., 1, :]))
    except ValueError as exc:
        raise ValueError("Degenerate water axis") from exc
    base = xyz[..., 0, :] + SHIFT * z
    return np.concatenate([xyz, np.stack((base + WIDTH * y, base - WIDTH * y), axis=-2)], axis=-2)


def placements(x, seed):
    require(seed in SEEDS, "Unknown direction split")
    rng = np.random.Generator(np.random.PCG64(seed))
    for radius in SHELLS:
        n = 0
        out = []
        while len(out) < 8:
            n += 1
            require(n < 10000, "Too many close approaches")
            direction = rng.standard_normal(3)
            q = rng.standard_normal(4)
            rotation = mp.op.quat_to_matrix(q[[3, 0, 1, 2]])
            pos = mp.op.transform_points(x, rotation, radius * mp.op.normalize(direction))
            if mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, pos).min() >= 1.45:
                out.append(pos)
        yield radius, np.asarray(out), n


def inputs(template, x, sets):
    xyz, q, dip, theta = physics.inputs(template, x, sets)
    batch = len(xyz)
    coords = torch.from_numpy(positions(xyz.numpy().reshape(-1, 3, 3))).reshape(batch, 10, 3)

    def fill(values):
        left, right = values.split(3, dim=1)
        pad = left[:, :2] * 0.0
        return torch.cat([left, pad, right, pad], dim=1)

    return coords, fill(q[None])[0], fill(dip), fill(theta)


def training(x, q, dip, quad, params):
    a, b, c, gamma = params.unbind()
    alpha = torch.stack((a, b, b, c, c)).repeat(2)
    field, h = physics.interaction(x, q, dip, quad, alpha, gamma)
    local = h[0, :15, :15]
    uniform = torch.eye(3, dtype=x.dtype, device=x.device).repeat(5, 1)
    f = field[:, :5, 5:].sum(2).reshape(-1, 15).T
    rhs = torch.cat([uniform, f], dim=1)
    induced = torch.linalg.solve(local, rhs)
    stack = f.T.reshape(-1, 8, 15)
    response = induced[:, 3:].T.reshape(-1, 8, 15)
    external = physics.ELECTRIC * stack @ response.transpose(1, 2)
    return uniform.T @ induced[:, :3], external, local, local @ induced - rhs, stack


def template(water, params):
    a, h, v, g = map(float, params)
    require(min(a, h, v, g) > 0 and np.isfinite(params).all(), "Invalid polarizability")
    t = deepcopy(water)
    require(
        t["z"] == [8, 1, 1] and len(t["coeff"][0]) == 5,
        "Use O,H,H with full original multipoles",
    )
    t["z"].extend([0, 0])
    t["q"].extend([0.0, 0.0])
    t["bonds"].extend([[0, 3], [0, 4]])
    t["recipe"].extend([[0, j, j, j] for j in (3, 4)])
    t["coeff"].extend([[0.0] * 5 for _ in (3, 4)])
    t.pop("smiles", None)
    t.update(
        alpha=[a, h, h, v, v],
        thole=g,
        virtual=[3, 4],
        order=["O", "H", "H", "V", "V"],
        labels="rigid water plus two polarization centers",
        mass_placeholder=1.0e-5,
    )
    return t


def evaluate(args, values):
    p = torch.tensor(values, dtype=torch.float64)
    u, r, h, y, f = training(*args, p)
    minimum = float(torch.linalg.eigvalsh(h).min())
    residue = float(y.abs().max())
    require(minimum > 1.0e-9 and residue < 1.0e-9 and torch.isfinite(r).all(), "Unstable response")
    np.testing.assert_allclose(r, r.transpose(1, 2), atol=1.0e-10, rtol=0)
    return u.numpy(), r.numpy(), dict(minimum=minimum, residual=residue), f.numpy()
