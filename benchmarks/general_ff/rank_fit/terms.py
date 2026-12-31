"""Fixed R1 multipoles and two-field induction for rigid translation labels only."""

from __future__ import annotations

import numpy as np
import torch

import axes
from native_rank import reference
from nonbonded.induction import ELECTRIC, masks
from rank_cluster.validation import response


def moments(row, x):
    """Vectorize R1's original frames. Indices are local to the same molecule and frame."""
    batch, n, _ = x.shape
    if n != len(row["z"]):
        raise ValueError("Incorrect molecule size")
    coeff = x.new_tensor(row["coeff"]).repeat(batch, 1)
    recipe = torch.tensor(row["recipe"], dtype=torch.long, device=x.device)
    if recipe[:, 1:].min() < 0 or recipe[:, 1:].max() >= n or coeff.shape != (n * batch, 5):
        raise ValueError("Invalid local recipe")
    orient, mask = axes.basis(x, recipe)
    dip, quad = axes.moments(coeff, orient.reshape(-1, 3, 3), mask.reshape(-1, 5))
    return dip.reshape(batch, n, 3), quad.reshape(batch, n, 3, 3) / 3.0


def fixed(a, b, xyz, *, force, zero=True, scalar=False):
    """Add only the non-monopole part to CP. Replace the entire polarization energy."""
    x = torch.as_tensor(xyz, dtype=torch.float64)
    n = len(a["z"])
    if scalar:
        mu, t = reference.moments({"a": a, "b": b}, x, True)
    else:
        m, t0 = moments(a, x[:, :n])
        d, t1 = moments(b, x[:, n:])
        mu, t = torch.cat([m, d], 1), torch.cat([t0, t1], 1)
    q = x.new_tensor(a["q"] + b["q"])
    alpha = x.new_tensor(a["alpha"] + b["alpha"])
    cross, mask = map(torch.from_numpy, masks(a, b))
    i, j = torch.nonzero(torch.triu(cross, 1), as_tuple=True)
    if force:
        # A pure translation does not rotate any permanent moment.
        offset = x.new_zeros((len(x), 1, 3), requires_grad=True)
        x = x + offset * torch.where(torch.arange(x.shape[1]) < n, -0.5, 0.5)[None, :, None]
    dr = (x[:, i] - x[:, j]).norm(dim=-1)
    delta = reference.permanent(x, q, mu, t, i, j) - (q[i] * q[j] / dr).sum(1)
    polarized, checks = response(x, q, mu, t, alpha, cross, mask)
    energy = {"delta": delta, "polar": polarized}
    if zero:
        plain, base = response(
            x, q, torch.zeros_like(mu), torch.zeros_like(t), alpha, cross, mask
        )
        energy["original"] = plain
        checks["residual"] = max(checks["residual"], base["residual"])
        if checks["minimum_eigenvalue"] != base["minimum_eigenvalue"]:
            raise ValueError("Multipole-dependent coupling")
    output = {}
    for k, e in energy.items():
        v = e * ELECTRIC
        output[k] = v.detach().numpy()
        if force:
            output[k + "_force"] = -torch.autograd.grad(v.sum(), offset, retain_graph=True)[0][
                :, 0
            ].numpy()
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Invalid fixed terms")
    return output, checks


def check(a, b, x):
    """Numerical rigid derivative, recomputing scalar local frames at every ± displacement."""
    numerical = {}
    h = 2.0e-5
    xyz = x[:1]
    delta = (
        np.eye(3)[:, None, :]
        * np.where(np.arange(x.shape[1]) < len(a["z"]), -0.5, 0.5)[None, :, None]
        * h
    )
    ref, _ = fixed(a, b, xyz, force=True, zero=False)
    calc, _ = fixed(
        a,
        b,
        np.concatenate((xyz + delta, xyz - delta, xyz)),
        force=False,
        zero=False,
        scalar=True,
    )
    for k, v in calc.items():
        numerical[k] = float(abs((v[3:6] - v[:3]) / (2 * h) - ref[k + "_force"][0]).max())
        if abs(v[-1] - ref[k][0]) > 1.0e-10 or numerical[k] > 2.0e-6:
            raise ValueError(("Frame or derivative", k, numerical[k]))
    return numerical
