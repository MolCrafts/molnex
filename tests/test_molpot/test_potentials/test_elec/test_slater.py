"""Slater-shell Coulomb kernels against numerical quadrature of the densities."""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pytest
import torch

from molpot.potentials.elec.slater import slater_overlap, slater_potential

DTYPE = torch.float64


def potential_by_quadrature(r: float, k: float) -> float:
    """Potential at ``r`` of ρ = k³/(8π) e^{−ks}: charge inside over r, plus the outer shells."""
    s, w = np.polynomial.legendre.leggauss(400)
    inner = 0.5 * r * (s + 1.0)
    inside = (0.5 * r * w * 0.5 * k**3 * inner**2 * np.exp(-k * inner)).sum() / r
    t, wt = np.polynomial.laguerre.laggauss(80)  # s = r + t / k
    outer = r + t / k
    outside = (wt * 0.5 * k**2 * outer * np.exp(-k * r)).sum()
    return float(inside + outside)


def overlap_by_quadrature(r: float, a: float, b: float) -> float:
    """∫ ρ(x) V(|x − R|) d³x on a Gauss-Laguerre × Gauss-Legendre grid.

    The grid sits on the narrower shell, so the integrand is the wider shell's
    smooth potential; the other order puts that potential's sharp core on a
    grid that does not resolve it.
    """
    a, b = min(a, b), max(a, b)
    t, wt = np.polynomial.laguerre.laggauss(120)
    c, wc = np.polynomial.legendre.leggauss(120)
    s = t[:, None] / b
    d = np.sqrt(s**2 + r**2 - 2.0 * s * r * c[None, :])
    v = (1.0 - np.exp(-a * d) * (1.0 + 0.5 * a * d)) / d
    return float((wt[:, None] * wc[None, :] * 0.25 * t[:, None] ** 2 * v).sum())


def decimal_reference(r: float, a: float, b: float) -> tuple[float, ...]:
    """Differentiate the two original poles with 110-digit central differences."""

    def energy(d: Decimal, x: Decimal, y: Decimal) -> Decimal:
        if x == y:
            t = x * d
            return (1 - (-t).exp() * (1 + 11 * t / 16 + 3 * t * t / 16 + t**3 / 48)) / d

        def pole(k: Decimal, l: Decimal) -> Decimal:
            diff = k**2 - l**2
            return (-k * d).exp() * l**4 * ((3 * k**2 - l**2) / diff**3 + k * d / (2 * diff**2))

        return (1 - pole(x, y) - pole(y, x)) / d

    with localcontext() as ctx:
        ctx.prec = 110
        args = [Decimal.from_float(v) for v in (r, a, b)]
        h = Decimal("1e-16")
        result = [float(energy(*args))]
        for i in range(3):
            plus = args.copy()
            minus = args.copy()
            plus[i] += h
            minus[i] -= h
            result.append(float((energy(*plus) - energy(*minus)) / (2 * h)))
        return tuple(result)


class TestSlaterPotential:
    @pytest.mark.parametrize(
        ("r", "k"), [(0.3, 3.7), (1.2, 3.7), (2.5, 11.8), (0.05, 24.6), (4.0, 1.9)]
    )
    def test_matches_the_density_it_claims(self, r: float, k: float) -> None:
        value, _, _ = slater_potential(torch.tensor(r, dtype=DTYPE), torch.tensor(k, dtype=DTYPE))
        assert float(value) == pytest.approx(potential_by_quadrature(r, k), rel=1e-9)

    def test_derivatives_are_the_derivatives(self) -> None:
        r = torch.linspace(0.2, 5.0, 25, dtype=DTYPE, requires_grad=True)
        k = torch.full_like(r, 3.1)
        value, first, second = slater_potential(r, k)
        (grad,) = torch.autograd.grad(value.sum(), r, create_graph=True)
        (hess,) = torch.autograd.grad(grad.sum(), r)
        torch.testing.assert_close(first, grad, rtol=1e-11, atol=1e-13)
        torch.testing.assert_close(second, hess, rtol=1e-10, atol=1e-12)

    def test_is_a_point_charge_far_away(self) -> None:
        r = torch.tensor(30.0, dtype=DTYPE)
        value, _, _ = slater_potential(r, torch.tensor(3.0, dtype=DTYPE))
        assert float(value) == pytest.approx(1.0 / 30.0, rel=1e-14)


class TestSlaterOverlap:
    @pytest.mark.parametrize(
        ("r", "a", "b"),
        [(1.0, 3.7, 4.8), (2.4, 3.7, 11.8), (0.4, 2.2, 3.1), (3.5, 1.9, 2.0), (1.7, 24.6, 3.6)],
    )
    def test_matches_the_two_densities(self, r: float, a: float, b: float) -> None:
        value = slater_overlap(*(torch.tensor(v, dtype=DTYPE) for v in (r, a, b)))
        assert float(value) == pytest.approx(overlap_by_quadrature(r, a, b), rel=2e-7)

    @pytest.mark.parametrize("r", [0.5, 1.5, 3.0])
    def test_equal_exponents(self, r: float) -> None:
        value = slater_overlap(*(torch.tensor(v, dtype=DTYPE) for v in (r, 3.3, 3.3)))
        assert float(value) == pytest.approx(overlap_by_quadrature(r, 3.3, 3.3), rel=2e-7)

    def test_is_continuous_through_equal_exponents(self) -> None:
        r = torch.tensor(1.3, dtype=DTYPE)
        b = torch.tensor(3.3, dtype=DTYPE)
        # Regression across the old relative-exponent threshold.
        inside = slater_overlap(r, b * (1.0 + 0.9e-3), b)
        outside = slater_overlap(r, b * (1.0 + 1.1e-3), b)
        reference = overlap_by_quadrature(1.3, 3.3 * (1.0 + 1.0e-3), 3.3)
        assert float(inside) == pytest.approx(reference, rel=1e-4)
        assert float(outside) == pytest.approx(reference, rel=1e-4)
        assert abs(float(inside - outside)) < 1e-4 * abs(reference)

    def test_is_symmetric_and_finite_at_contact(self) -> None:
        r = torch.tensor([1e-3, 0.7, 2.0], dtype=DTYPE)
        a = torch.tensor([3.7, 3.7, 3.7], dtype=DTYPE)
        b = torch.tensor([5.1, 5.1, 5.1], dtype=DTYPE)
        torch.testing.assert_close(
            slater_overlap(r, a, b), slater_overlap(r, b, a), rtol=1e-9, atol=0.0
        )
        assert torch.isfinite(slater_overlap(r, a, b)).all()

    def test_gradient_is_finite_where_the_equal_form_is_used(self) -> None:
        r = torch.tensor([0.8, 1.6], dtype=DTYPE, requires_grad=True)
        k = torch.tensor([3.3, 3.3], dtype=DTYPE, requires_grad=True)
        value = slater_overlap(r, k, k.detach().clone().requires_grad_(True))
        grads = torch.autograd.grad(value.sum(), (r, k))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize(
        ("dtype", "etol", "gtol"), [(torch.float32, 1e-6, 4e-6), (torch.float64, 2e-13, 2e-12)]
    )
    def test_nearly_equal_exponents_and_series_boundary(
        self, dtype: torch.dtype, etol: float, gtol: float
    ) -> None:
        # At the second pair the previous single-precision partial fractions
        # gave a negative energy and exponent derivatives over three orders
        # of magnitude larger than the physical ones.
        rows = [(0.93, 3.3, 3.3 * factor) for factor in (1.00099, 1.00101, 1.0, 1.0000003, 1.004)]
        rows.extend((d, 3.0, 5.0) for d in (1.0 - 1.0e-6, 1.0, 1.0 + 1.0e-6))
        rows.extend([(0.01, 3.7, 4.8), (12.0, 31.0, 31.2), (4.0, 3.0, 100.0), (0.125, 1.0, 1.0)])
        x = torch.tensor(rows, dtype=dtype, requires_grad=True)
        y = slater_overlap(*x.T.unbind(0))
        (grad,) = torch.autograd.grad(y.sum(), x)
        assert (y > 0).all()
        # Use the values actually representable at the requested precision.
        ref = torch.tensor(
            [decimal_reference(*row) for row in x.detach().tolist()], dtype=torch.float64
        )
        torch.testing.assert_close(y.double(), ref[:, 0], atol=etol, rtol=etol)
        torch.testing.assert_close(grad.double(), ref[:, 1:], atol=gtol, rtol=gtol)

    def test_equal_exponents_have_nonzero_difference_curvature(self) -> None:
        k = torch.tensor(3.3, dtype=DTYPE)
        r = torch.tensor(0.93, dtype=DTYPE)
        delta = torch.zeros((), dtype=DTYPE, requires_grad=True)
        result = slater_overlap(r, k + delta, k - delta)
        (first,) = torch.autograd.grad(result, delta, create_graph=True)
        (second,) = torch.autograd.grad(first, delta)
        assert float(first.detach()) == pytest.approx(0.0, abs=1e-14)
        h = 1.0e-3
        a = decimal_reference(0.93, 3.3 + h, 3.3 - h)[0]
        b = decimal_reference(0.93, 3.3, 3.3)[0]
        assert float(second) < -0.01
        assert float(second) == pytest.approx(2 * (a - b) / h**2, abs=2e-8)

    def test_overlap_fullgraph_with_gradients_and_broadcasting(self) -> None:
        r = torch.tensor([[1e-4], [0.93], [3.0]], dtype=DTYPE)
        a = torch.tensor([3.3, 8.0, 3.3], dtype=DTYPE)
        b = torch.tensor([3.3, 1.0, 3.303333], dtype=DTYPE)

        def energy(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            return slater_overlap(x, y, z).sum()

        kernel = torch.func.grad_and_value(energy, argnums=(0, 1, 2))
        report = torch._dynamo.explain(kernel)(r, a, b)
        assert report.graph_count == 1 and report.graph_break_count == 0
        compiled = torch.compile(kernel, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(r, a, b), kernel(r, a, b))
