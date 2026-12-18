"""Differentiate energies at supplied snapshots in two choices of rigid local frames."""

from __future__ import annotations

import numpy as np
import torch

from native_rank import export, frames
from native_release import finite
from native_tables import oracle
from nonbonded.induction import ELECTRIC, THOLE
from nonbonded.pair_export import INNER, REAL


def unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def rotated(row, x):
    """Reconstruct lab tensors from the projected AMOEBA description."""
    sites = row.get("frames")
    if not sites:
        return torch.zeros_like(x), x.new_zeros((*x.shape, 3))
    dipoles = []
    buckingham = []
    for i, site in enumerate(sites):
        ids = site["atoms"]
        if not ids:
            dipoles.append(x.new_zeros((len(x), 3)))
            buckingham.append(x.new_zeros((len(x), 3, 3)))
            continue
        z = unit(x[:, ids[0]] - x[:, i])
        if len(ids) == 1:
            dipoles.append(z * site["mu"][2])
            axial = z[:, :, None] * z[:, None, :]
            buckingham.append(
                site["theta"][2][2] * (1.5 * axial - 0.5 * torch.eye(3, dtype=x.dtype))
            )
            continue
        y = unit(torch.linalg.cross(z, x[:, ids[1]] - x[:, i]))
        lab = torch.stack([torch.linalg.cross(y, z), y, z], dim=2)
        dipoles.append(lab @ x.new_tensor(site["mu"]))
        buckingham.append(lab @ x.new_tensor(site["theta"]) @ lab.transpose(1, 2))
    return torch.stack(dipoles, dim=1), torch.stack(buckingham, dim=1)


def moments(tables, x, original):
    d, t = [], []
    start = 0
    for row in tables.values():
        part = x[:, start : start + len(row["z"])]
        if original:
            m, q = zip(*(frames.original(row, f) for f in part), strict=True)
            lab, quad = torch.stack(m), torch.stack(q)
        else:
            lab, quad = rotated(row, part)
        d.append(lab)
        t.append(quad / 3.0)
        start += len(row["z"])
    return torch.cat(d, dim=1), torch.cat(t, dim=1)


def dot(v, w):
    return (v * w).sum(-1)


def permanent(x, q, mu, tensor, i, j):
    # Contract derivatives of the vacuum Coulomb Green function. Tensor
    # is one third of the conventional Buckingham quadrupole.
    r = x[:, i] - x[:, j]
    d = r.norm(dim=-1)
    m, n = mu[:, i], mu[:, j]
    u, v = tensor[:, i], tensor[:, j]
    a, b = dot(m, r), dot(n, r)
    p = (u @ r.unsqueeze(-1)).squeeze(-1)
    t = (v @ r.unsqueeze(-1)).squeeze(-1)
    c, e = dot(p, r), dot(t, r)
    value = q[i] * q[j] / d
    value = value + (q[i] * b - q[j] * a + dot(m, n)) / d**3
    value = value + 3 * (q[i] * e + q[j] * c - a * b) / d**5
    value = value + 6 * (dot(m, t) - dot(n, p)) / d**5 - 15 * (a * e - b * c) / d**7
    value = value + 105 * c * e / d**9 - 60 * dot(p, t) / d**7 + 6 * (u * v).sum((-2, -1)) / d**5
    return value.sum(1)


def mutual(x, q, mu, tensor, alpha, cross):
    """Small independent dense solve with Thole-damped fields through quadrupole."""
    n = x.shape[1]
    eye = torch.eye(n, dtype=x.dtype)
    r = x[:, :, None] - x[:, None, :]
    d = torch.sqrt(dot(r, r) + eye)
    s = THOLE * d**3 / torch.sqrt(alpha[:, None] * alpha[None])
    decay = torch.exp(-s)
    f3 = (1.0 - decay) / d**3
    f5 = 3.0 * (1.0 - (1.0 + s) * decay) / d**5
    f7 = 15.0 * (1.0 - (1.0 + s + 0.6 * s * s) * decay) / d**7
    v = (tensor[:, None] @ r.unsqueeze(-1)).squeeze(-1)
    radial = q[None] * f3 + dot(mu[:, None], r) * f5 + dot(v, r) * f7
    fields = radial[..., None] * r - f3[..., None] * mu[:, None] - 2 * f5[..., None] * v
    rhs = (fields * cross[..., None]).sum(2).flatten(1)
    identity = torch.eye(3, dtype=x.dtype)
    blocks = f3[..., None, None] * identity - f5[..., None, None] * r[..., None] * r[..., None, :]
    coupling = (blocks * (1.0 - eye)[..., None, None]).transpose(2, 3).reshape(-1, 3 * n, 3 * n)
    inv = torch.diag((1.0 / alpha).repeat_interleave(3))
    matrix = inv + coupling
    induced = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    residual = (matrix @ induced.unsqueeze(-1)).squeeze(-1) - rhs
    return -0.5 * dot(induced, rhs), matrix, residual


def inputs(params, xyz):
    tables = params["molecules"]
    size = [len(r["z"]) for r in tables.values()]
    if xyz.ndim != 3 or xyz.shape[1:] != (sum(size), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid molecular coordinates")
    ids = np.repeat(np.arange(len(size)), size)
    cross = ids[:, None] != ids[None, :]
    i, j = np.triu_indices(len(ids), k=1)
    distance = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
    gas = finite.gas_window(params)
    window = dict(taper=gas[0], cut=gas[1]) if gas else {}
    if distance.min() <= INNER or distance.max() >= finite.distance_limit(params):
        raise ValueError("Snapshot outside the finite range")
    initial = np.asarray(params["initial"])
    internal = np.linalg.norm(initial[i] - initial[j], axis=-1)
    rigid = float(abs((distance - internal)[:, ~cross[i, j]]).max())
    i, j = np.nonzero(np.triu(cross, 1))
    q = np.concatenate([r["q"] for r in tables.values()])
    settings = params["settings"]
    polar = settings["polarization"]
    alpha = np.concatenate([r["alpha"] for r in tables.values()]) if polar else None
    if polar and any(r["thole"] != THOLE for r in tables.values()):
        raise ValueError("Unexpected Thole damping")
    x = torch.as_tensor(xyz, dtype=torch.float64).requires_grad_(True)
    electric = ELECTRIC if export.use_amoeba(settings) else REAL
    if settings["penetration"]:
        args, _ = oracle.inputs(
            export.radial(tables),
            [dict(name=k, molecule=a) for a, k in enumerate(tables)],
            64.0,
            xyz,
            **window,
        )
        radial = oracle.short(x, *args[1:], electric=electric, **window)
    else:
        radial = x.new_zeros(len(x))
    return (
        x,
        radial,
        rigid,
        torch.from_numpy(q),
        torch.from_numpy(i),
        torch.from_numpy(j),
        torch.from_numpy(cross),
        None if alpha is None else torch.from_numpy(alpha),
        electric,
    )


def evaluate(params, xyz, *, original=False, grad=True):
    x, short, rigid, q, i, j, cross, alpha, electric = inputs(params, xyz)
    dip, quad = moments(params["molecules"], x, original)
    perm = permanent(x, q, dip, quad, i, j)
    response = torch.zeros_like(perm)
    diagnostics = {"rigid": rigid}
    if alpha is not None:
        response, matrix, residual = mutual(x, q, dip, quad, alpha, cross)
        low = float(torch.linalg.eigvalsh(matrix.detach()).min())
        error = float(residual.detach().abs().max())
        if not low > 0 or not error <= 1e-10:
            raise ValueError("Unstable response")
        diagnostics.update(minimum_eigenvalue=low, residual=error)
    energy = torch.stack((perm * electric, response * electric, short), dim=1)
    f = -torch.autograd.grad(energy.sum(), x)[0].numpy() if grad else None
    if not torch.isfinite(energy).all() or (grad and not np.isfinite(f).all()):
        raise ValueError("Nonfinite independent reference")
    return energy.detach().numpy(), f, diagnostics
