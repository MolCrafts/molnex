"""Reconstruct molecular frames, vacuum energies, SCF and forces from static tables."""

from __future__ import annotations

import math

import torch


def unit(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def vectors(x, c):
    center, h1, h2 = x.reshape(-1, 3, 3).unbind(1)
    u, v = unit(h1 - center), unit(h2 - center)
    z = unit(torch.stack((u + v, -u, -v), 1)).reshape(-1, 3)
    second = torch.stack((u - v, h2 - h1, h1 - h2), 1).reshape(-1, 3)
    y = unit(torch.linalg.cross(z, second))
    ex = torch.linalg.cross(y, z)
    mx, mz, axial, delta, xz = c.T
    dip = mx[:, None] * ex + mz[:, None] * z

    def outer(a, b):
        return a[:, :, None] * b[:, None, :]

    identity = torch.eye(3, dtype=x.dtype)
    # The operator coefficient Q in Q : grad grad is one third of Buckingham theta.
    q = (
        axial[:, None, None] * (outer(z, z) - identity / 3)
        + delta[:, None, None] * (outer(ex, ex) - outer(y, y))
        + xz[:, None, None] * (outer(z, ex) + outer(ex, z))
    ) / 3
    return dip, q


def dot(a, b):
    return (a * b).sum(-1)


def vacuum(x, q, mu, tensor):
    """Derivatives of 1/r through fourth order, contracted with traceless moments."""
    i, j = torch.triu_indices(len(x), len(x), offset=1)
    cross = i // 3 != j // 3
    i, j = i[cross], j[cross]
    r = x[i] - x[j]
    d = r.norm(dim=1)
    a, b = dot(mu[i], r), dot(mu[j], r)
    p = torch.bmm(tensor[i], r[:, :, None]).squeeze(2)
    t = torch.bmm(tensor[j], r[:, :, None]).squeeze(2)
    c, e = dot(r, p), dot(r, t)
    value = q[i] * q[j] / d
    value = value + (q[i] * b - q[j] * a + dot(mu[i], mu[j])) / d**3
    value = value + 3 * (q[i] * e + q[j] * c - a * b) / d**5
    value = value + 6 * (dot(mu[i], t) - dot(mu[j], p)) / d**5 - 15 * (a * e - b * c) / d**7
    value = value + 105 * c * e / d**9 - 60 * dot(p, t) / d**7
    value = value + 6 * (tensor[i] * tensor[j]).sum((1, 2)) / d**5
    return value.sum()


def mutual(x, q, mu, tensor, response):
    """A dense linear solve with intermolecular direct fields and Thole mutual coupling."""
    alpha = response["alpha_A3"]
    polar = x.new_tensor([alpha["O"], alpha["H"], alpha["H"]] * (len(x) // 3))
    eye = torch.eye(3, dtype=x.dtype)
    n = len(x)
    site = torch.arange(n)
    off = site[:, None] != site[None]
    cross = site[:, None] // 3 != site[None] // 3
    r = x[:, None] - x[None]
    distance = r.norm(dim=-1).masked_fill(~off, 1.0)
    s = response["thole"] * distance**3 / torch.sqrt(polar[:, None] * polar[None])
    kernel = torch.exp(-s)
    f3 = (1 - kernel) / distance**3
    f5 = 3 * (1 - (1 + s) * kernel) / distance**5
    f7 = 15 * (1 - (1 + s + 0.6 * s * s) * kernel) / distance**7
    # Gradients at i due to source j, using the actual site positions.
    t = torch.einsum("jab,ijb->ija", tensor, r)
    radial = q[None] * f3 + dot(mu[None], r) * f5 + dot(t, r) * f7
    field = radial[:, :, None] * r - f3[:, :, None] * mu[None] - 2 * f5[:, :, None] * t
    rhs = (field * cross[:, :, None]).sum(1).reshape(-1)
    blocks = f5[:, :, None, None] * r[:, :, :, None] * r[:, :, None, :] - f3[:, :, None, None] * eye
    kernel = (blocks * off[:, :, None, None]).permute(0, 2, 1, 3).reshape(3 * n, 3 * n)
    matrix = torch.diag(1 / torch.repeat_interleave(polar, 3)) - kernel
    induced = torch.linalg.solve(matrix, rhs)
    residual = float((matrix.detach() @ induced.detach() - rhs.detach()).abs().max())
    eigen = float(torch.linalg.eigvalsh(matrix.detach()).min())
    if not math.isfinite(eigen) or eigen <= 0 or not residual < 1e-10:
        raise ValueError("Unstable or unconverged response")
    return -0.5 * (induced @ rhs), dict(
        residual=residual,
        minimum_eigenvalue=eigen,
        peak_induced=float(induced.detach().reshape(-1, 3).norm(dim=1).max()),
    )


def energy(x, request, tables):
    names = [row["species"] for row in request["components"]]
    q = x.new_tensor([tables[k]["q_e"] for k in names]).reshape(-1)
    c = x.new_tensor([tables[k]["coefficients"] for k in names]).reshape(-1, 5)
    mu, tensor = vectors(x, c)
    rank = request["electrostatics"]["permanent_rank"]
    polar = request["electrostatics"]["polarization"]
    if (rank < 1 and mu.count_nonzero()) or (rank < 2 and tensor.count_nonzero()):
        raise ValueError("Inactive terms appeared in the parameter table")
    permanent = vacuum(x, q, mu, tensor)
    response = x.new_zeros(())
    qa = {}
    if polar:
        response, qa = mutual(x, q, mu, tensor, request["response"])
    constant = 332.063713 if rank or polar else 332.06371
    return constant * permanent, constant * response, qa


def evaluate(xyz, request, tables, difference=False):
    x = torch.tensor(xyz, dtype=torch.float64, requires_grad=True)
    p, u, qa = energy(x, request, tables)
    e = p + u
    forces = -torch.autograd.grad(e, x)[0]
    result = dict(
        total=float(e.detach()),
        permanent=float(p.detach()),
        polar=float(u.detach()),
        force=forces.tolist(),
        **qa,
    )
    if difference:
        step = 1e-5
        worst = 0.0
        for i in range(len(x)):
            for j in range(3):

                def displaced(d, i=i, j=j):
                    r = x.detach().clone()
                    r[i, j] += d
                    a, b, _ = energy(r, request, tables)
                    return float(a + b)

                diff = (displaced(-step) - displaced(step)) / (2 * step)
                worst = max(worst, abs(diff - float(forces[i, j])))
        if worst > 1e-5:
            raise ValueError("Force finite difference failure")
        result["finite_difference"] = worst
    return result
