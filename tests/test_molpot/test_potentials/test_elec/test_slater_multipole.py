"""The MBIS-model pair energy against an independent route through the potential it implies."""

from __future__ import annotations

import math

import pytest
import torch
from tensordict import TensorDict

from molix.compile import Compiler
from molpot.potentials.elec.slater import slater_overlap, slater_potential
from molpot.potentials.elec.slater_multipole import SlaterMultipole

DTYPE = torch.float64
COULOMB = 332.0637141491396


def site(seed: int) -> dict[str, torch.Tensor]:
    """One atom's parameters: a nucleus, two shells, a dipole and a traceless quadrupole."""
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn(3, 3, dtype=DTYPE, generator=g)
    theta = theta + theta.T
    theta = theta - torch.eye(3, dtype=DTYPE) * theta.trace() / 3
    return {
        "core": torch.tensor(6.0 + seed, dtype=DTYPE),
        "shell_population": torch.tensor([1.6, 4.5], dtype=DTYPE) + 0.1 * seed,
        "shell_inverse_width": torch.tensor([24.6, 3.7], dtype=DTYPE) + 0.3 * seed,
        "dipole": 0.3 * torch.randn(3, dtype=DTYPE, generator=g),
        "quadrupole": 0.4 * theta,
    }


def batch(pos: torch.Tensor, relation: int = 0) -> TensorDict:
    n = pos.shape[0]
    rows = [(i, j) for i in range(n) for j in range(n) if i != j]
    return TensorDict(
        {
            "atoms": TensorDict(
                {"pos": pos, "batch": torch.zeros(n, dtype=torch.long)}, batch_size=[n]
            ),
            "graphs": TensorDict({}, batch_size=[1]),
            "pairs": TensorDict(
                {
                    "pair_index": torch.tensor(rows),
                    "relation": torch.full((len(rows),), relation, dtype=torch.int8),
                },
                batch_size=[len(rows)],
            ),
        },
        batch_size=[],
    )


def stacked(sites: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {name: torch.stack([s[name] for s in sites]) for name in sites[0]}


def spherical_potential(
    p: torch.Tensor, origin: torch.Tensor, a: dict[str, torch.Tensor]
) -> torch.Tensor:
    d = (p - origin).norm()
    shells = sum(
        n * slater_potential(d, k)[0]
        for n, k in zip(a["shell_population"], a["shell_inverse_width"], strict=True)
    )
    return a["core"] / d - shells


def moment_potential(
    p: torch.Tensor, origin: torch.Tensor, a: dict[str, torch.Tensor]
) -> torch.Tensor:
    r = p - origin
    d = r.norm()
    return a["dipole"] @ r / d**3 + r @ a["quadrupole"] @ r / d**5


def moments_in(potential, at: torch.Tensor, b: dict[str, torch.Tensor]) -> torch.Tensor:
    """Energy of ``b``'s dipole and quadrupole in a potential: μ·∇Φ + ⅓ Θ:∇∇Φ."""
    grad = torch.autograd.functional.jacobian(potential, at)
    hess = torch.autograd.functional.hessian(potential, at)
    return b["dipole"] @ grad + (b["quadrupole"] * hess).sum() / 3


def reference(
    xa: torch.Tensor, a: dict[str, torch.Tensor], xb: torch.Tensor, b: dict[str, torch.Tensor]
) -> float:
    r = (xb - xa).norm()
    energy = a["core"] * b["core"] / r
    for n, k in zip(b["shell_population"], b["shell_inverse_width"], strict=True):
        energy = energy - a["core"] * n * slater_potential(r, k)[0]
    for n, k in zip(a["shell_population"], a["shell_inverse_width"], strict=True):
        energy = energy - b["core"] * n * slater_potential(r, k)[0]
        for m, q in zip(b["shell_population"], b["shell_inverse_width"], strict=True):
            energy = energy + n * m * slater_overlap(r, k, q)
    energy = energy + moments_in(lambda p: spherical_potential(p, xa, a), xb, b)
    energy = energy + moments_in(lambda p: spherical_potential(p, xb, b), xa, a)
    energy = energy + moments_in(lambda p: moment_potential(p, xa, a), xb, b)
    return float(COULOMB * energy)


def energy(
    pos: torch.Tensor,
    params: dict[str, torch.Tensor],
    *,
    special=(0.0, 0.0, 0.5),
    relation=0,
    cutoff=50.0,
) -> torch.Tensor:
    potential = SlaterMultipole(cutoff=cutoff, special=special, coulomb=COULOMB)
    return potential.graph_energy(batch(pos, relation), **params)[0]


class TestSlaterMultipole:
    @pytest.mark.parametrize("separation", [1.6, 3.0, 6.5])
    def test_pair_energy_is_the_energy_of_one_atom_in_the_others_potential(
        self, separation: float
    ) -> None:
        a, b = site(0), site(1)
        xa = torch.tensor([0.1, -0.2, 0.3], dtype=DTYPE)
        xb = xa + separation * torch.tensor([0.48, 0.6, -0.64], dtype=DTYPE)
        got = float(energy(torch.stack([xa, xb]), stacked([a, b])))
        assert got == pytest.approx(reference(xa, a, xb, b), rel=1e-10, abs=1e-10)

    def test_the_moment_moment_term_does_not_depend_on_which_atom_is_the_source(self) -> None:
        a, b = site(2), site(3)
        xa, xb = torch.zeros(3, dtype=DTYPE), torch.tensor([1.9, 0.7, -1.1], dtype=DTYPE)
        forward = moments_in(lambda p: moment_potential(p, xa, a), xb, b)
        backward = moments_in(lambda p: moment_potential(p, xb, b), xa, a)
        assert float(forward) == pytest.approx(float(backward), rel=1e-11)
        # and the potential is symmetric under exchanging the two atoms' rows
        pos, params = torch.stack([xa, xb]), stacked([a, b])
        swapped = {name: value.flip(0) for name, value in params.items()}
        torch.testing.assert_close(
            energy(pos, params), energy(pos.flip(0), swapped), rtol=1e-12, atol=0
        )

    def test_far_apart_it_is_the_point_multipole_energy(self) -> None:
        a, b = site(0), site(1)
        xa, xb = torch.zeros(3, dtype=DTYPE), torch.tensor([14.0, 3.0, -5.0], dtype=DTYPE)
        r = (xb - xa).norm()
        qa = a["core"] - a["shell_population"].sum()
        qb = b["core"] - b["shell_population"].sum()
        point_a = lambda p: qa / (p - xa).norm() + moment_potential(p, xa, a)  # noqa: E731
        charge_b = lambda p: qb / (p - xb).norm()  # noqa: E731
        expected = COULOMB * (
            qa * qb / r + moments_in(point_a, xb, b) + moments_in(charge_b, xa, a)
        )
        assert float(energy(torch.stack([xa, xb]), stacked([a, b]))) == pytest.approx(
            float(expected), rel=1e-11
        )

    def test_energy_is_invariant_when_positions_and_moments_turn_together(self) -> None:
        sites = [site(s) for s in range(4)]
        g = torch.Generator().manual_seed(7)
        pos = 2.5 * torch.randn(4, 3, dtype=DTYPE, generator=g)
        params = stacked(sites)
        axis = torch.tensor([0.2, -0.7, 0.4], dtype=DTYPE)
        axis = axis / axis.norm()
        cross = torch.tensor(
            [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=DTYPE
        )
        turn = (
            torch.eye(3, dtype=DTYPE) + math.sin(0.9) * cross + (1 - math.cos(0.9)) * cross @ cross
        )
        turned = dict(params)
        turned["dipole"] = params["dipole"] @ turn.T
        turned["quadrupole"] = turn @ params["quadrupole"] @ turn.T
        shift = torch.tensor([3.0, -1.0, 2.0], dtype=DTYPE)
        torch.testing.assert_close(
            energy(pos @ turn.T + shift, turned), energy(pos, params), rtol=1e-11, atol=0
        )

    def test_special_weights_and_cutoff(self) -> None:
        a, b = site(0), site(1)
        pos = torch.tensor([[0.0, 0.0, 0.0], [2.2, 0.4, -0.3]], dtype=DTYPE)
        params = stacked([a, b])
        full = energy(pos, params)
        torch.testing.assert_close(energy(pos, params, relation=3), 0.5 * full, rtol=1e-13, atol=0)
        assert float(energy(pos, params, relation=1)) == 0.0
        assert float(energy(pos, params, cutoff=2.0)) == 0.0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_no_cutoff_keeps_excluded_rows_finite(self, dtype: torch.dtype) -> None:
        pos = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.4, 0.5]], dtype=dtype, requires_grad=True)
        params = {k: v.to(dtype) for k, v in stacked([site(0), site(1)]).items()}
        # Only the forward row contributes. The reverse row must have zero
        # energy and force even when the cutoff itself is infinite.
        finite = energy(pos, params, cutoff=100.0)
        unbounded = energy(pos, params, cutoff=math.inf)
        torch.testing.assert_close(unbounded, finite)
        (grad,) = torch.autograd.grad(unbounded, pos)
        (expected,) = torch.autograd.grad(finite, pos)
        torch.testing.assert_close(grad, expected)

    def test_forces_are_finite_and_sum_to_zero(self) -> None:
        sites = [site(s) for s in range(3)]
        pos = torch.tensor(
            [[0.0, 0.0, 0.0], [1.4, 0.3, 0.1], [0.2, 2.1, -0.8]], dtype=DTYPE, requires_grad=True
        )
        (grad,) = torch.autograd.grad(energy(pos, stacked(sites)), pos)
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad.sum(0), torch.zeros(3, dtype=DTYPE), atol=1e-9, rtol=0)

    def test_a_non_positive_coulomb_constant_is_refused(self) -> None:
        with pytest.raises(ValueError, match="coulomb"):
            SlaterMultipole(cutoff=10.0, special=(0.0, 0.0, 0.5), coulomb=0.0)

    def test_an_imaged_pair_is_priced_at_its_image(self) -> None:
        a, b = site(0), site(1)
        pos = torch.tensor([[0.0, 0.0, 0.0], [2.2, 0.4, -0.3]], dtype=DTYPE)
        far = pos + torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=DTYPE)
        frame = batch(far)
        index = frame["pairs", "pair_index"]
        frame["pairs", "pair_diff"] = pos[index[:, 1]] - pos[index[:, 0]]
        potential = SlaterMultipole(cutoff=10.0, special=(0.0, 0.0, 0.5), coulomb=COULOMB)
        torch.testing.assert_close(
            potential.graph_energy(frame, **stacked([a, b]))[0],
            energy(pos, stacked([a, b])),
            rtol=1e-13,
            atol=0,
        )

    @pytest.mark.slow
    def test_compiles_without_graph_breaks(self) -> None:
        potential = SlaterMultipole(cutoff=10.0, special=(0.0, 0.0, 0.5), coulomb=COULOMB)
        pos = torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.3, 0.1], [0.2, 2.1, -0.8]], dtype=DTYPE)
        explanation = Compiler.explain(
            potential, batch(pos), **stacked([site(s) for s in range(3)])
        )
        assert (explanation.graph_count, explanation.graph_break_count) == (1, 0), (
            explanation.break_sites
        )

    def test_potential_at_is_the_energy_of_a_unit_probe_charge(self) -> None:
        a, b = site(0), site(1)
        pos = torch.tensor([[0.0, 0.0, 0.0], [1.3, 0.2, -0.4]], dtype=DTYPE)
        probe = torch.tensor([2.9, -1.7, 1.1], dtype=DTYPE)
        potential = SlaterMultipole(cutoff=50.0, special=(1.0, 1.0, 1.0), coulomb=COULOMB)
        phi = potential.potential_at(probe[None], pos, **stacked([a, b]))
        unit = {
            "core": torch.tensor(1.0, dtype=DTYPE),
            "shell_population": torch.zeros(2, dtype=DTYPE),
            "shell_inverse_width": torch.ones(2, dtype=DTYPE),
            "dipole": torch.zeros(3, dtype=DTYPE),
            "quadrupole": torch.zeros(3, 3, dtype=DTYPE),
        }
        expected = sum(
            energy(torch.stack([x, probe]), stacked([s, unit]))
            for x, s in zip(pos, (a, b), strict=True)
        )
        torch.testing.assert_close(phi[0], expected, rtol=1e-12, atol=0)
