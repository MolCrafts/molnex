"""Frozen isolated-source interaction and the two finite-density angular terms."""

from __future__ import annotations

import numpy as np
import torch

from field_response.common import require
from native_rank import reference
from rank_coulomb import selection
from rank_fit import terms
from shell_contact import coupling


def parts(left, right, x):
    """Correct q to shell potential derivatives at the other site's point moments."""
    n = len(left["z"])
    r = x[:, None, n:] - x[:, :n, None]
    d = torch.linalg.vector_norm(r, dim=3)

    def components(row, coords, side):
        mu, t = terms.moments(row, coords)
        core, charge, k = [x.new_tensor(row[name]) for name in ("core", "q", "grid")]
        u = d * k[side]
        f = (core - charge)[side] * torch.exp(-u)
        dip = f * (1 + u + 0.5 * u.square())
        quad = dip + f * (u**3 / 6)
        return mu, t * 3.0, dip, quad

    ma, qa, da, ta = components(left, x[:, :n], (slice(None), None))
    mb, qb, db, tb = components(right, x[:, n:], (None, slice(None)))
    a = (ma[:, :, None] * r).sum(3)
    b = (mb[:, None] * r).sum(3)
    va = (r * (qa[:, :, None] @ r.unsqueeze(-1)).squeeze(-1)).sum(3)
    vb = (r * (qb[:, None] @ r.unsqueeze(-1)).squeeze(-1)).sum(3)
    dipole = ((db * a - da * b) / d**3).sum((1, 2))
    quadrupole = ((tb * va + ta * vb) / d**5).sum((1, 2))
    return reference.ELECTRIC * torch.stack((dipole, quadrupole), 1)


def native(a, b, xyz):
    params = dict(
        settings=selection.settings(2),
        initial=xyz[0].tolist(),
        molecules=dict(left=a, right=b),
        profile="gas16",
    )
    energy, g, info = reference.evaluate(params, xyz, original=True)
    require(info["rigid"] < 1e-10 and not energy[:, 1].any(), "Nonrigid electrostatic scan")
    return energy.sum(1), g


def result(energy, f, n):
    net = 0.5 * (f[:, n:].sum(1) - f[:, :n].sum(1))
    require(abs(f.sum(1)).max() < 1e-6 and np.isfinite(energy).all(), "Non-conserved force")
    return np.column_stack((energy, net))


def evaluate(a, b, xyz):
    x = torch.tensor(xyz, requires_grad=True)
    e, f = native(a, b, xyz)
    delta = parts(a, b, x)
    forces = [
        -torch.autograd.grad(delta[:, k].sum(), x, retain_graph=k == 0)[0].numpy() for k in range(2)
    ]
    n = len(a["z"])
    values = delta.detach().numpy()
    complete = f + forces[0] + forces[1]
    measured = dict(
        J=result(e, f, n),
        C=result(e + values.sum(1), complete, n),
        D=result(values[:, 0], forces[0], n),
        Q=result(values[:, 1], forces[1], n),
    )
    np.testing.assert_allclose(
        measured["C"], measured["J"] + measured["D"] + measured["Q"], atol=1e-9, rtol=0
    )
    return measured, f, complete


def shell(row):
    core = np.asarray(row["core"])
    params = (core, (core - np.asarray(row["q"]))[:, None], np.asarray(row["grid"])[:, None])
    return dict(row, shells={"grid": params})


def molpot(a, b, x):
    left, right = shell(a), shell(b)
    direct = coupling.inputs(left, right, x)
    return coupling.direct(coupling.kernel(), direct, left, right, len(x), "grid", 2) * (
        reference.ELECTRIC / coupling.COULOMB
    )


def oracle(a, b, xyz):
    x = torch.tensor(xyz, requires_grad=True)
    y = molpot(a, b, x)
    force = -torch.autograd.grad(y.sum(), x)[0].numpy()
    return result(y.detach().numpy(), force, len(a["z"])), force
