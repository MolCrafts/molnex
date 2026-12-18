"""Independent differentiable Cartesian energy on explicit atoms for parameter audits."""

from __future__ import annotations

import torch

from bonded_profiles import physics as h
from bonded_profiles import vdw


def values(g, position, terms, profile=h.INTERNAL):
    def tensor(a):
        return torch.as_tensor(a, dtype=position.dtype, device=position.device)

    def endpoints(family):
        return position[:, family.index, :].unbind(2)

    def norm(v):
        return torch.linalg.vector_norm(v, dim=-1)

    def dot(a, b):
        return (a * b).sum(-1)

    def angle(a, b):
        return torch.atan2(norm(torch.linalg.cross(a, b)), dot(a, b))

    def dihedral(a, b, c, d):
        t = c - b
        n, m = torch.linalg.cross(t, a - b), torch.linalg.cross(t, d - c)
        return torch.atan2(dot(torch.linalg.cross(n, m), t) / norm(t), dot(n, m))

    def vibrate(family, coeff, value, morse):
        scale, linear = coeff[family.owner].unbind(-1)
        seed = tensor(family.seed[family.owner])
        shift = -linear / (2 * scale)
        if morse:
            alpha = seed[:, 2]
            length = seed[:, 0] - torch.log1p(-alpha * shift) / alpha
            depth = scale * (1 - alpha * shift) ** 2 / alpha.square()
            e = depth * (1 - torch.exp(-alpha * (value - length))) ** 2
        else:
            e = scale * (value - seed[:, 0] - shift) ** 2
        return e.sum(1)

    b, a, p, i = terms
    u, v = endpoints(g.bond)
    bond = vibrate(g.bond, b, norm(u - v), profile.morse)
    u, v, w = endpoints(g.angle)
    bend = vibrate(g.angle, a, angle(u - v, w - v), False)
    phi = dihedral(*endpoints(g.proper))
    coeff = p[g.proper.owner]
    orders = torch.arange(1, profile.orders + 1, dtype=position.dtype)
    constant = (coeff * tensor([1, -1, 1, -1])) if profile == h.OPLS else coeff.abs()
    proper = (constant + coeff * torch.cos(phi[..., None] * orders)).sum((1, 2))
    chi = dihedral(*endpoints(g.improper))
    plane = ((1 - torch.cos(2 * chi)) * i[g.improper.owner, 0] / 3).sum(1)
    left, right = g.pairs.T
    r = norm(position[:, left] - position[:, right])
    u, v = tensor(g.sigma[left]), tensor(g.sigma[right])
    sigma = (u + v) / 2 if profile.mix == "arithmetic" else (u * v).sqrt()
    eps = (tensor(g.well[left]) * tensor(g.well[right])).sqrt()
    eps = eps * (1 - (1 - profile.lj14) * tensor(g.onefour))
    lj = (4 * eps * ((sigma / r) ** 12 - (sigma / r) ** 6)).sum(1)
    charge = tensor(g.charge[left]) * tensor(g.charge[right])
    elec = (vdw.COULOMB * charge * (1 - (1 - profile.coul14) * tensor(g.onefour)) / r).sum(1)
    return torch.stack([bond, bend, proper, plane, lj, elec], 1)


def derivatives(g, x, terms, profile=h.INTERNAL, *, create_graph=False):
    pos = torch.tensor(x, dtype=terms[0].dtype, requires_grad=True)
    energy = values(g, pos, terms, profile)
    force = -torch.autograd.grad(
        energy.sum(), pos, create_graph=create_graph, retain_graph=create_graph
    )[0]
    return energy, force
