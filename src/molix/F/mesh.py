"""Particle-mesh transfer of PME and P3M: ``molix::mesh_spread`` / ``molix::mesh_gather``.

Native CPU and CUDA kernels (``csrc/molix/src/mesh``) evaluate the assignment
stencil a mesh Ewald method spends its particle time in: per axis ``order``
nodes around each particle, weighted by a polynomial in the particle's offset
(the Lagrange family of PME, orders 3–7, or the cardinal B-splines of P3M,
orders 1–5 — :class:`molpot.potentials.elec.lib.mesh_interpolator.MeshInterpolator`
is the reference both are generated from).

* ``mesh_spread(rel, coef, shape, order, method, deriv)`` →
  ``(C, nx, ny, nz)``: ``Σ_i Σ_d coef[i, d, c] W_d(rel_i, node)``;
* ``mesh_gather(rel, mesh, order, method, deriv)`` → ``(n, D, C)``:
  ``Σ_node W_d(rel_i, node) mesh[c, node]``,

``rel`` ``(n, 3)`` the particles' mesh coordinates (``n_axis`` × fractional
coordinate) — computed by the caller, so their dependence on the positions and
the cell is ordinary autograd. ``D`` = 1 / 3 / 6 node-weight derivative
components for ``deriv`` 0 / 1 / 2 (the value; ``∂/∂r_x,y,z``; ``xx yy zz xy xz
yz``). Spread and gather are adjoint at each ``deriv``, and the derivative of
either with respect to ``rel`` is the other's next ``deriv``: the autograd
below composes forces, virials and the second derivatives of a force loss out
of the two ops. A third derivative with respect to ``rel`` is refused.

The ops are opaque to dynamo (C++ Meta kernels, Python autograd), so a
compiled or exported mesh term keeps them as single nodes.
"""

from __future__ import annotations

import torch
from torch import Tensor

FAMILY = {"Lagrange": 0, "P3M": 1}

# Component of deriv k+1 that is ∂_a of component d of deriv k: _RAISE[k][d][a] (Python ints, so a
# traced backward holds no tensor constant).
_RAISE = (
    ((0, 1, 2),),  # deriv 0 → 1: the value's ∂_a is component a
    ((0, 3, 4), (3, 1, 5), (4, 5, 2)),  # deriv 1 → 2: (d, a) → xx yy zz xy xz yz
)


def mesh_spread(
    rel: Tensor, coef: Tensor, shape: tuple[int, int, int], order: int, method: str, deriv: int = 0
) -> Tensor:
    """Assign ``coef`` ``(n, D, C)`` to the mesh ``shape`` with the ``deriv`` stencil.

    Returns:
        The mesh ``(C, *shape)``.
    """
    nx, ny, nz = shape
    return torch.ops.molix.mesh_spread(rel, coef, nx, ny, nz, order, FAMILY[method], deriv)


def mesh_gather(rel: Tensor, mesh: Tensor, order: int, method: str, deriv: int = 0) -> Tensor:
    """Read ``mesh`` ``(C, nx, ny, nz)`` at the particles with the ``deriv`` stencil.

    Returns:
        ``(n, D, C)``.
    """
    return torch.ops.molix.mesh_gather(rel, mesh, order, FAMILY[method], deriv)


def _third_order() -> RuntimeError:
    return RuntimeError(
        "molix mesh ops: a third derivative with respect to the particle positions is not "
        "implemented (the stencil polynomials are differentiated twice)"
    )


def _contract(grad: Tensor, raised: Tensor, deriv: int) -> Tensor:
    """``Σ_{d,c} grad[i, d, c] · raised[i, R(d, a), c]`` → ``(n, 3)``: the ``rel`` gradient."""
    table = _RAISE[deriv]
    return torch.stack(
        [
            sum((grad[:, d, :] * raised[:, table[d][a], :]).sum(-1) for d in range(len(table)))
            for a in range(3)
        ],
        dim=-1,
    )


def _saved(ctx) -> tuple[Tensor, Tensor]:  # noqa: ANN001
    """The saved inputs, detached unless this backward builds a graph (``create_graph``).

    A first-order backward (MD forces) returns values: computed from the attached ``rel`` they would
    carry its graph, which dynamo reports as a leaked leaf and breaks the compiled region on. A
    second-order one (a force loss) needs that graph and keeps it.
    """
    rel, other = ctx.saved_tensors
    if torch.is_grad_enabled():
        return rel, other
    return rel.detach(), other.detach()


def _setup(ctx, inputs, output) -> None:  # noqa: ANN001
    ctx.save_for_backward(inputs[0], inputs[1])
    ctx.args = inputs[2:]


def _spread_backward(ctx, grad_mesh: Tensor):  # noqa: ANN001
    rel, coef = _saved(ctx)
    _, _, _, order, family, deriv = ctx.args
    grad_rel = grad_coef = None
    if ctx.needs_input_grad[1]:
        grad_coef = torch.ops.molix.mesh_gather(rel, grad_mesh, order, family, deriv)
    if ctx.needs_input_grad[0]:
        if deriv >= 2:
            raise _third_order()
        raised = torch.ops.molix.mesh_gather(rel, grad_mesh, order, family, deriv + 1)
        grad_rel = _contract(coef, raised, deriv)
    return grad_rel, grad_coef, None, None, None, None, None, None


def _gather_setup(ctx, inputs, output) -> None:  # noqa: ANN001
    ctx.save_for_backward(inputs[0], inputs[1])
    ctx.args = inputs[2:]


def _gather_backward(ctx, grad: Tensor):  # noqa: ANN001
    rel, mesh = _saved(ctx)
    order, family, deriv = ctx.args
    grad_rel = grad_mesh = None
    if ctx.needs_input_grad[1]:
        nx, ny, nz = mesh.shape[1], mesh.shape[2], mesh.shape[3]
        grad_mesh = torch.ops.molix.mesh_spread(rel, grad, nx, ny, nz, order, family, deriv)
    if ctx.needs_input_grad[0]:
        if deriv >= 2:
            raise _third_order()
        raised = torch.ops.molix.mesh_gather(rel, mesh, order, family, deriv + 1)
        grad_rel = _contract(grad, raised, deriv)
    return grad_rel, grad_mesh, None, None, None


def _install_autograd() -> None:
    """Python autograd over the C++ CPU / CUDA / Meta kernels (as ``molix::scatter_sum``)."""
    if getattr(torch.ops.molix, "mesh_spread", None) is None:
        return
    torch.library.register_autograd("molix::mesh_spread", _spread_backward, setup_context=_setup)
    torch.library.register_autograd(
        "molix::mesh_gather", _gather_backward, setup_context=_gather_setup
    )


_install_autograd()
