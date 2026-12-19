"""Permutation-safe molecular axes for scalar, graph-predicted permanent moments.

The topology recipe stores up to three reference atoms per site. A signed x axis
is allowed only for inequivalent references. The y axis is a pseudovector, so its
odd components never enter a permanent tensor.
"""

from __future__ import annotations

import molpy as mp
import torch

_FRAMES = mp.ff.charge.MultipoleFrames
NONE, ZX, AXIAL, BISECT = _FRAMES.NONE, _FRAMES.ZX, _FRAMES.AXIAL, _FRAMES.BISECT
PAIR, THREE, NORMAL, LINE = _FRAMES.PAIR, _FRAMES.THREE, _FRAMES.NORMAL, _FRAMES.LINE


def frames(z, pairs, eq, node):
    """Assign local atoms once for a single graph or a disjoint batch."""
    topology = mp.Topology(len(z))
    topology.add_bonds(pairs)
    if topology.n_bonds != len(pairs):
        raise ValueError("Repeated bond in local frame topology")
    return _FRAMES.from_topology(
        topology, z, eq, linear=node[:, 21].astype(bool), planar=node[:, 22].astype(bool)
    )


def recipes(z, pairs, eq, node):
    """Store the reference atoms in the encoder's four-column layout."""
    return frames(z, pairs, eq, node).recipes


def _norm(x):
    return x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(1e-10)


def differentiating(*values):
    """Keep Torch operations inside compiled models and live derivative traces."""
    return torch.compiler.is_compiling() or any(
        v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None
        for v in values
    )


def basis(x, recipe):
    """Evaluate static local axes in MolPy. Keep coordinate derivatives in Torch."""
    if differentiating(x):
        return differentiable_basis(x, recipe)
    if recipe.dtype not in (torch.int32, torch.int64):
        raise ValueError("Local references must be integer atom indices")
    frame = _FRAMES(recipe.cpu().long().numpy())
    orient, masks = frame.basis(x.detach().cpu().double().numpy())
    return (
        torch.as_tensor(orient, device=x.device, dtype=x.dtype),
        torch.as_tensor(masks, device=x.device),
    )


def differentiable_basis(x, recipe):
    """Coordinate-dependent part of the force model, using MolPy's fixed reference atoms."""
    if x.ndim == 3:
        m, n, _ = x.shape
        rows = recipe.repeat(m, 1)
        rows[:, 1:] += torch.arange(m, device=rows.device).repeat_interleave(n)[:, None] * n
        orient, masks = differentiable_basis(x.reshape(-1, 3), rows)
        return orient.reshape(m, n, 3, 3), masks.reshape(m, n, 5)
    kind, i, j, k = recipe.T
    a, b, c = (_norm(x.index_select(0, idx) - x) for idx in (i, j, k))
    t = kind[:, None]
    z = torch.where(t == BISECT, a + b, a)
    z = torch.where(t == LINE, a - b, z)
    z = torch.where(t == THREE, a + b + c, z)
    z = torch.where(t == NORMAL, torch.linalg.cross(a - b, c - b), z)
    live = (t != NONE) & (z.norm(dim=1, keepdim=True) > 1e-6)
    ez = _norm(z) * live
    # For PAIR the terminal atom can borrow two atoms attached to its neighbour.
    # Their difference flips under the exchange, and only its tensor square survives.
    v = torch.where(t == BISECT, a - b, torch.where(t == PAIR, b - c, b))
    v = v - (v * ez).sum(1, keepdim=True) * ez
    transverse = (
        live & ((t == ZX) | (t == PAIR) | (t == BISECT)) & (v.norm(dim=1, keepdim=True) > 1e-6)
    )
    ex = _norm(v) * transverse
    ey = torch.linalg.cross(ez, ex)
    signed = transverse & (t == ZX)
    masks = torch.cat([signed, live & (t != NORMAL) & (t != LINE), live, transverse, signed], dim=1)
    return torch.stack([ex, ey, ez], 1), masks


def moments(coefficients, axes, masks):
    """Map (μx, μz, axial, biaxial, xz) to a vector and traceless Buckingham tensor."""
    if differentiating(coefficients, axes):
        return differentiable_moments(coefficients, axes, masks)
    result = mp.ff.charge.AtomicMultipoles.from_local(
        coefficients.detach().cpu().double().numpy(),
        axes.detach().cpu().double().numpy(),
        masks.detach().cpu().numpy(),
    )
    return (coefficients.new_tensor(result.dipoles), coefficients.new_tensor(result.quadrupoles))


def differentiable_moments(coefficients, axes, masks):
    """Cartesian readout in the training and differentiable force models."""
    ex, ey, ez = axes.unbind(1)
    mx, mz, zz, delta, xz = (coefficients * masks).unbind(1)

    def outer(a, b):
        return a.unsqueeze(-1) * b.unsqueeze(-2)

    ident = torch.eye(3, device=axes.device, dtype=axes.dtype)
    mu = mx[:, None] * ex + mz[:, None] * ez
    theta = (
        zz[:, None, None] * (outer(ez, ez) - ident / 3)
        + delta[:, None, None] * (outer(ex, ex) - outer(ey, ey))
        + xz[:, None, None] * (outer(ex, ez) + outer(ez, ex))
    )
    return mu, theta


def local_components(mu, theta, axes, masks):
    if not differentiating(mu, theta, axes):
        source = mp.ff.charge.AtomicMultipoles(
            mu.detach().cpu().double().numpy(), theta.detach().cpu().double().numpy()
        )
        return mu.new_tensor(
            source.local_components(
                axes.detach().cpu().double().numpy(), masks.detach().cpu().numpy()
            )
        )
    ex, ey, ez = axes.unbind(1)

    def dot(a, b):
        return (a * b).sum(1)

    def quad(a, b):
        return torch.einsum("na,nab,nb->n", a, theta, b)

    return (
        torch.stack(
            [
                dot(mu, ex),
                dot(mu, ez),
                1.5 * quad(ez, ez),
                0.5 * (quad(ex, ex) - quad(ey, ey)),
                quad(ex, ez),
            ],
            1,
        )
        * masks
    )
