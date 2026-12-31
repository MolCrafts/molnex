"""Tests for :mod:`molix.F.mesh` — the particle-mesh transfer kernels of PME and P3M."""

from __future__ import annotations

import pytest
import torch

from molix.F.mesh import mesh_gather, mesh_spread
from molpot.potentials.elec.lib import MeshInterpolator

STENCILS = [("Lagrange", p) for p in range(3, 8)] + [("P3M", p) for p in range(1, 6)]
SHAPE = (7, 6, 5)


def _reference_stencil(rel: torch.Tensor, order: int, method: str):
    """The explicit stencil (the former torch path): (order**3, n) weights, wrapped node indices."""
    interp = MeshInterpolator(torch.eye(3, dtype=rel.dtype), SHAPE, order, method)
    if order % 2 == 0:
        centre = torch.floor(rel)
        offset = rel - (centre + 0.5)
    else:
        centre = torch.round(rel)
        offset = rel - centre
    w = interp._compute_1d_weights(offset)  # (order, n, 3)
    first = centre.long() + 1 - (order + 1) // 2
    nodes = torch.arange(order)
    a, b, g = (t.flatten() for t in torch.meshgrid(nodes, nodes, nodes, indexing="ij"))
    weights = w[a, :, 0] * w[b, :, 1] * w[g, :, 2]
    n = torch.tensor(SHAPE)
    ix = (first[None, :, 0] + a[:, None]) % n[0]
    iy = (first[None, :, 1] + b[:, None]) % n[1]
    iz = (first[None, :, 2] + g[:, None]) % n[2]
    return weights, ix, iy, iz


def _rel(n: int = 9, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, generator=g, dtype=torch.float64) * torch.tensor(SHAPE) * 2 - 3.0


class TestMeshSpreadGather:
    @pytest.mark.parametrize(("method", "order"), STENCILS)
    def test_spread_is_the_explicit_stencil(self, method, order):
        rel = _rel()
        q = torch.randn(9, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
        weights, ix, iy, iz = _reference_stencil(rel, order, method)
        want = torch.zeros(2, *SHAPE, dtype=torch.float64)
        for c in range(2):
            want[c].index_put_((ix, iy, iz), q[:, c] * weights, accumulate=True)
        torch.testing.assert_close(mesh_spread(rel, q[:, None, :], SHAPE, order, method), want)

    @pytest.mark.parametrize(("method", "order"), STENCILS)
    def test_gather_is_the_explicit_stencil(self, method, order):
        rel = _rel()
        mesh = torch.randn(
            2, *SHAPE, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
        )
        weights, ix, iy, iz = _reference_stencil(rel, order, method)
        want = (mesh[:, ix, iy, iz] * weights).sum(1).T
        torch.testing.assert_close(mesh_gather(rel, mesh, order, method)[:, 0, :], want)

    @pytest.mark.parametrize(("method", "order"), [("Lagrange", 6), ("P3M", 4)])
    def test_first_and_second_derivatives(self, method, order):
        rel = _rel(5).requires_grad_()
        q = torch.randn(5, 1, 1, dtype=torch.float64, requires_grad=True)
        mesh = torch.randn(1, *SHAPE, dtype=torch.float64, requires_grad=True)

        def spread(r, c):
            return mesh_spread(r, c, SHAPE, order, method)

        def gather(r, m):
            return mesh_gather(r, m, order, method)

        assert torch.autograd.gradcheck(spread, (rel, q))
        assert torch.autograd.gradcheck(gather, (rel, mesh))
        assert torch.autograd.gradgradcheck(spread, (rel, q))
        assert torch.autograd.gradgradcheck(gather, (rel, mesh))

    def test_a_third_derivative_is_refused(self):
        rel = _rel(3).requires_grad_()
        mesh = torch.randn(1, *SHAPE, dtype=torch.float64)
        (g1,) = torch.autograd.grad(mesh_gather(rel, mesh, 4, "P3M").sum(), rel, create_graph=True)
        (g2,) = torch.autograd.grad(g1.sum(), rel, create_graph=True)
        with pytest.raises(RuntimeError, match="third derivative"):
            torch.autograd.grad(g2.sum(), rel)

    def test_an_order_outside_the_family_is_refused(self):
        with pytest.raises(RuntimeError, match="Lagrange order"):
            mesh_gather(_rel(2), torch.zeros(1, *SHAPE, dtype=torch.float64), 2, "Lagrange")

    @pytest.mark.gpu
    @pytest.mark.parametrize(("method", "order"), [("Lagrange", 6), ("P3M", 5)])
    def test_cuda_matches_cpu(self, method, order):
        rel = _rel(64)
        q = torch.randn(64, 3, 2, dtype=torch.float64)
        mesh = torch.randn(2, *SHAPE, dtype=torch.float64)
        for deriv, coef in ((0, q[:, :1]), (1, q)):
            torch.testing.assert_close(
                mesh_spread(rel.cuda(), coef.cuda(), SHAPE, order, method, deriv).cpu(),
                mesh_spread(rel, coef, SHAPE, order, method, deriv),
            )
        for deriv in (0, 1, 2):
            torch.testing.assert_close(
                mesh_gather(rel.cuda(), mesh.cuda(), order, method, deriv).cpu(),
                mesh_gather(rel, mesh, order, method, deriv),
            )


@pytest.mark.slow
class TestMeshCompile:
    def test_spread_gather_and_their_gradient_trace_to_one_graph(self):
        from molix.autograd import leaf
        from molix.compile import Compiler

        def energy_and_forces(rel: torch.Tensor, q: torch.Tensor):
            rel = leaf(rel)
            with torch.enable_grad():
                mesh = mesh_spread(rel, q, SHAPE, 6, "Lagrange")
                energy = (mesh_gather(rel, mesh, 6, "Lagrange") * q).sum()
                (grad,) = torch.autograd.grad(energy, rel)
            return energy.detach(), -grad

        explanation = Compiler.explain(
            energy_and_forces, _rel(8), torch.randn(8, 1, 1, dtype=torch.float64)
        )
        assert explanation.graph_count == 1
        assert explanation.graph_break_count == 0
