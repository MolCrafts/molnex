"""Unscaled self-consistent induction energy and forces, using only static tables."""

from __future__ import annotations

import math

import torch


def energy(x, q, groups, alpha=None):
    n = len(x)
    between = groups[:, None] != groups[None]
    i, j = torch.triu_indices(n, n, 1)
    idx = between[i, j]
    a, b = i[idx], j[idx]
    coulomb = (q[a] * q[b] / (x[a] - x[b]).norm(dim=1)).sum()
    # These values are the two real-unit constants in the pinned engine.
    if alpha is None:
        return 332.06371 * coulomb, x.new_zeros(()), {}
    if not (alpha > 0).all() or not torch.isfinite(alpha).all():
        raise ValueError("Invalid site polarizability")
    r = x[i] - x[j]
    dist = r.norm(dim=1)
    if dist.min() < 0.4 or dist.max() >= 12:
        raise ValueError("Unsupported geometry")
    t = 0.39 * dist**3 / (alpha[i] * alpha[j]).sqrt()
    decay = torch.exp(-t)
    d3 = (1 - decay) / dist**3
    d5 = 3 * (1 - (1 + t) * decay) / dist**5
    eye = torch.eye(3, dtype=x.dtype)
    negT = d3[:, None, None] * eye - d5[:, None, None] * torch.einsum("ia,ib->iab", r, r)
    matrix = x.new_zeros(n, n, 3, 3)
    matrix[i, j] = negT
    matrix[j, i] = negT
    h = matrix.transpose(1, 2).reshape(3 * n, 3 * n) + torch.diag((1 / alpha).repeat_interleave(3))
    field = x.new_zeros((n, 3))
    damped = (r * d3[:, None])[idx]
    field.index_add_(0, a, q[b, None] * damped)
    field.index_add_(0, b, -q[a, None] * damped)
    rhs = field.flatten()
    induced = torch.linalg.solve(h, rhs)
    residual = float((h @ induced - rhs).detach().abs().max())
    eigen = float(torch.linalg.eigvalsh(h.detach()).min())
    if not residual < 1e-10 or not eigen > 0:
        raise ValueError("Unstable response")
    polarization = -0.5 * 332.063713 * induced.dot(rhs)
    return (
        332.063713 * coulomb,
        polarization,
        dict(
            residual=residual,
            minimum_eigenvalue=eigen,
            peak_induced=float(induced.detach().view(n, 3).norm(dim=1).max()),
        ),
    )


def evaluate(xyz, request, tables, *, difference=False):
    active = request["electrostatics"]["polarization"]
    items = [tables[r["species"]] for r in request["components"]]
    if any(("alpha_A3" in t) != active or (active and t["thole"] != 0.39) for t in items):
        raise ValueError("Unrequested response or inconsistent damping")
    x = torch.tensor(xyz, dtype=torch.double, requires_grad=True)
    q = x.new_tensor([v for t in items for v in t["q_e"]])
    labels = torch.tensor([i for i, t in enumerate(items) for _ in t["z"]])
    alpha = x.new_tensor([v for t in items for v in t["alpha_A3"]]) if active else None
    fixed, polar, info = energy(x, q, labels, alpha)
    full = fixed + polar
    f = -torch.autograd.grad(full, x)[0]
    if (
        not torch.isfinite(f).all()
        or not math.isfinite(float(full.detach()))
        or float(f.sum(0).norm()) > 1e-9
        or float(polar.detach()) > 1e-12
    ):
        raise ValueError("Energy or force invariant")
    fd = 0.0
    if difference:
        for i in range(len(x)):
            for k in range(3):
                h = torch.zeros_like(x)
                h[i, k] = 1e-5
                left = sum(energy(x.detach() - h, q, labels, alpha)[:2])
                right = sum(energy(x.detach() + h, q, labels, alpha)[:2])
                fd = max(fd, float(abs((left - right) / 2e-5 - f[i, k])))
        if fd > 1e-5:
            raise ValueError("Numerical derivative mismatch")
    return dict(
        total=float(full.detach()),
        permanent=float(fixed.detach()),
        polar=float(polar.detach()),
        force=f.tolist(),
        finite_difference=fd,
        **info,
    )
