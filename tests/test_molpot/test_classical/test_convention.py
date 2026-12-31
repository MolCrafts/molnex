"""Moves between non-bonded conventions, each against an independent calculation."""

from __future__ import annotations

import math

import pytest
import torch
from tensordict import TensorDict

from molpot.classical.convention import MixingFit, OneFourFold, PairConvention

DTYPE = torch.float64
COULOMB = 332.0637141491396
AMBER = PairConvention("arithmetic", 0.5, 1 / 1.2)
OPLS = PairConvention("geometric", 0.5, 0.5)
EPSILON = torch.tensor([0.11, 0.016, 0.21, 0.016, 0.0], dtype=DTYPE)
SIGMA = torch.tensor([3.40, 2.65, 2.96, 2.65, 1.0], dtype=DTYPE)


class TestPairConvention:
    def test_pair_sigma_follows_the_rule(self) -> None:
        a, b = torch.tensor(2.0, dtype=DTYPE), torch.tensor(8.0, dtype=DTYPE)
        assert float(AMBER.pair_sigma(a, b)) == 5.0
        assert float(OPLS.pair_sigma(a, b)) == 4.0

    def test_the_slope_is_the_derivative_of_the_energy(self) -> None:
        r = torch.tensor([2.6, 3.1, 4.4], dtype=DTYPE, requires_grad=True)
        kwargs = {
            "epsilon": torch.tensor(0.09, dtype=DTYPE),
            "sigma": torch.tensor(3.2, dtype=DTYPE),
            "charge_product": torch.tensor(-21.0, dtype=DTYPE),
        }
        energy, slope = AMBER.one_four(r, **kwargs)
        (auto,) = torch.autograd.grad(energy.sum(), r)
        torch.testing.assert_close(slope, auto, rtol=1e-12, atol=0)
        assert energy[1].item() == pytest.approx(
            0.5 * 4 * 0.09 * ((3.2 / 3.1) ** 12 - (3.2 / 3.1) ** 6) - 21.0 / 1.2 / 3.1, rel=1e-13
        )

    def test_an_unknown_rule_is_refused(self) -> None:
        with pytest.raises(ValueError, match="mixing"):
            PairConvention("sixthpower", 0.5, 0.5)


class TestMixingFit:
    def objective(self, sigma: torch.Tensor) -> torch.Tensor:
        """Weighted squared error of ln(pair σ) over every pair i ≤ j, written out directly."""
        i, j = torch.triu_indices(5, 5)
        aim = AMBER.pair_sigma(SIGMA[i], SIGMA[j])
        return (
            EPSILON[i] * EPSILON[j] * (OPLS.pair_sigma(sigma[i], sigma[j]) / aim).log() ** 2
        ).sum()

    def test_the_fit_is_a_minimum_of_the_objective_it_states(self) -> None:
        fitted = MixingFit(AMBER, OPLS).fit(EPSILON, SIGMA)
        probe = fitted.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(self.objective(probe), probe)
        # Atoms 1 and 3 share (ε, σ) and move together; atom 4 has ε = 0 and does not move.
        tied = torch.stack([grad[0], grad[1] + grad[3], grad[2]])
        torch.testing.assert_close(tied, torch.zeros(3, dtype=DTYPE), atol=1e-12, rtol=0)
        assert float(fitted[1]) == float(fitted[3])
        assert float(fitted[4]) == 1.0
        assert float(self.objective(fitted)) < float(self.objective(SIGMA))

    def test_the_residual_reports_the_unlike_pairs(self) -> None:
        fit = MixingFit(AMBER, OPLS)
        residual = fit.residual(EPSILON, SIGMA, fit.fit(EPSILON, SIGMA))
        pairs = [(0, 1), (0, 2), (1, 2)]  # classes: atoms 0, 1 (= 3), 2
        worst = max(
            abs(
                float(OPLS.pair_sigma(SIGMA[a], SIGMA[b]) / AMBER.pair_sigma(SIGMA[a], SIGMA[b]))
                - 1
            )
            for a, b in pairs
        )
        assert residual.max_before == pytest.approx(worst, rel=1e-12)
        assert residual.rms_after < residual.rms_before
        assert residual.max_after < residual.max_before

    def test_an_arithmetic_target_is_fitted_too(self) -> None:
        back = MixingFit(OPLS, AMBER)
        fitted = back.fit(EPSILON, SIGMA)
        residual = back.residual(EPSILON, SIGMA, fitted)
        assert residual.rms_after < residual.rms_before
        assert float(fitted[4]) == 1.0

    def test_a_pair_with_its_own_row_is_left_out_of_the_fit(self) -> None:
        crossed = torch.zeros(5, 5, dtype=torch.bool)
        crossed[0, 2] = crossed[2, 0] = True
        fit = MixingFit(AMBER, OPLS)
        fitted = fit.fit(EPSILON, SIGMA, crossed=crossed)
        i, j = torch.triu_indices(5, 5)
        keep = ~crossed[i, j]

        def objective(sigma: torch.Tensor) -> torch.Tensor:
            aim = AMBER.pair_sigma(SIGMA[i], SIGMA[j])
            error = (OPLS.pair_sigma(sigma[i], sigma[j]) / aim).log() ** 2
            return (EPSILON[i] * EPSILON[j] * error)[keep].sum()

        probe = fitted.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(objective(probe), probe)
        tied = torch.stack([grad[0], grad[1] + grad[3], grad[2]])
        torch.testing.assert_close(tied, torch.zeros(3, dtype=DTYPE), atol=1e-12, rtol=0)
        assert not torch.equal(fitted, fit.fit(EPSILON, SIGMA))
        # the residual counts the pairs that still follow the rule: (0, 1) and (1, 2)
        residual = fit.residual(EPSILON, SIGMA, fitted, crossed=crossed)
        worst = max(
            abs(
                float(OPLS.pair_sigma(SIGMA[a], SIGMA[b]) / AMBER.pair_sigma(SIGMA[a], SIGMA[b]))
                - 1
            )
            for a, b in ((0, 1), (1, 2))
        )
        assert residual.max_before == pytest.approx(worst, rel=1e-12)
        assert residual.rms_after < residual.rms_before

    def test_one_rule_on_both_sides_changes_nothing(self) -> None:
        fit = MixingFit(AMBER, PairConvention("arithmetic", 0.5, 0.5))
        torch.testing.assert_close(fit.fit(EPSILON, SIGMA), SIGMA, rtol=0, atol=0)

    def test_a_non_positive_sigma_is_refused(self) -> None:
        with pytest.raises(ValueError, match="sigma"):
            MixingFit(AMBER, OPLS).fit(EPSILON, SIGMA * torch.tensor([1, 1, 0, 1, 1]))


def chain() -> TensorDict:
    """A four-atom chain 0-1-2-3 and a fifth atom on 1 that no proper row reaches."""
    pairs = [(a, b) for a in range(5) for b in range(5) if a != b]
    separation = {(0, 3): 3, (3, 4): 3}
    relation = [separation.get((min(a, b), max(a, b)), 1) for a, b in pairs]
    column = lambda values: torch.tensor(values)  # noqa: E731
    return TensorDict(
        {
            "bonds": TensorDict(
                {"bond_index": column([[0, 1, 2, 1], [1, 2, 3, 4]])}, batch_size=[]
            ),
            "angles": TensorDict(
                {"atomi": column([0, 1]), "atomj": column([1, 2]), "atomk": column([2, 3])},
                batch_size=[2],
            ),
            "propers": TensorDict(
                {name: column([n]) for n, name in enumerate(("atomi", "atomj", "atomk", "atoml"))},
                batch_size=[1],
            ),
            "pairs": TensorDict(
                {"pair_index": column(pairs), "relation": column(relation)}, batch_size=[len(pairs)]
            ),
        },
        batch_size=[],
    )


PARAMS = {
    "epsilon": torch.tensor([0.11, 0.09, 0.09, 0.17, 0.02], dtype=DTYPE),
    "sigma": torch.tensor([3.3, 3.4, 3.4, 3.0, 2.6], dtype=DTYPE),
    "reference_sigma": torch.tensor([3.4, 3.4, 3.4, 2.9, 2.6], dtype=DTYPE),
    "charge": torch.tensor([-0.4, 0.1, 0.2, -0.5, 0.1], dtype=DTYPE),
    "bond_k": torch.tensor([310.0, 260.0, 320.0, 340.0], dtype=DTYPE),
    "bond_r0": torch.tensor([1.52, 1.53, 1.43, 1.09], dtype=DTYPE),
    "angle_k": torch.tensor([58.0, 50.0], dtype=DTYPE),
    "angle_theta0": torch.tensor([111.0, 108.5], dtype=DTYPE),
    "torsion_k": torch.tensor([[0.2, -0.1, 0.15, 0.0]], dtype=DTYPE),
}


def difference(r: torch.Tensor, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """``E₁₄(AMBER) − E₁₄(OPLS)`` of atoms 0 and 3 placed from internal coordinates."""
    one = torch.ones_like(phi)
    i = torch.stack([r[0] * theta[0].cos() * one, r[0] * theta[0].sin() * one, 0 * one])
    reach = r[2] * theta[1].sin()
    l = torch.stack(  # noqa: E741
        [(r[1] - r[2] * theta[1].cos()) * one, reach * phi.cos(), reach * phi.sin()]
    )
    d = (l - i).norm(dim=0)
    eps = (PARAMS["epsilon"][0] * PARAMS["epsilon"][3]).sqrt()
    qq = COULOMB * PARAMS["charge"][0] * PARAMS["charge"][3]

    def pair(convention: PairConvention, sigma: torch.Tensor) -> torch.Tensor:
        s = convention.pair_sigma(sigma[0], sigma[3])
        lj = 4 * eps * ((s / d) ** 12 - (s / d) ** 6)
        return convention.lj14 * lj + convention.coul14 * qq / d

    return pair(AMBER, PARAMS["reference_sigma"]) - pair(OPLS, PARAMS["sigma"])


class TestOneFourFold:
    def fold(self):
        return OneFourFold(OPLS, AMBER, coulomb=COULOMB).fold(chain(), **PARAMS)

    def test_the_series_takes_the_cosine_coefficients_of_the_difference(self) -> None:
        _, _, k, residual = self.fold()
        phi = 2 * math.pi * torch.arange(720, dtype=DTYPE) / 720
        d = difference(PARAMS["bond_r0"][:3], torch.deg2rad(PARAMS["angle_theta0"]), phi)
        added = k - PARAMS["torsion_k"]
        for n in range(1, 5):
            a = 2 * (d * (n * phi).cos()).mean()
            assert float(added[0, n - 1]) == pytest.approx(float((-1) ** (n + 1) * a), abs=1e-9)
        # the folded series reproduces the difference up to a constant and orders above 4
        series = sum(
            added[0, n - 1] * (1 + (n * phi - (0 if n % 2 else math.pi)).cos()) for n in range(1, 5)
        )
        left = (d - d.mean()) - (series - series.mean())
        assert float(left.square().mean().sqrt()) == pytest.approx(
            residual.unrepresented_rms, rel=1e-6
        )
        assert (residual.folded, residual.unfolded) == (1, 1)

    def test_equilibrium_values_move_by_the_averaged_gradient(self) -> None:
        r0, theta0, _, _ = self.fold()
        r = PARAMS["bond_r0"][:3].clone().requires_grad_(True)
        theta = torch.deg2rad(PARAMS["angle_theta0"]).requires_grad_(True)
        phi = 2 * math.pi * torch.arange(72, dtype=DTYPE) / 72
        g_r, g_theta = torch.autograd.grad(difference(r, theta, phi).mean(), (r, theta))
        torch.testing.assert_close(
            r0[:3], PARAMS["bond_r0"][:3] - g_r / (2 * PARAMS["bond_k"][:3]), rtol=1e-12, atol=0
        )
        torch.testing.assert_close(
            theta0,
            PARAMS["angle_theta0"] - torch.rad2deg(g_theta / (2 * PARAMS["angle_k"])),
            rtol=1e-12,
            atol=0,
        )
        assert float(r0[3]) == 1.09  # the bond no proper row runs over

    def test_equal_conventions_and_sigma_move_nothing(self) -> None:
        same = dict(PARAMS, reference_sigma=PARAMS["sigma"])
        r0, theta0, k, residual = OneFourFold(OPLS, OPLS, coulomb=COULOMB).fold(chain(), **same)
        torch.testing.assert_close(r0, PARAMS["bond_r0"], rtol=0, atol=0)
        torch.testing.assert_close(theta0, PARAMS["angle_theta0"], rtol=0, atol=0)
        torch.testing.assert_close(k, PARAMS["torsion_k"], rtol=0, atol=0)
        assert residual.unrepresented_rms == 0.0

    def test_a_pair_two_rows_end_on_is_shared(self) -> None:
        frame = chain()
        frame["propers"] = TensorDict(
            {
                name: torch.tensor([n, 3 - n])
                for n, name in enumerate(("atomi", "atomj", "atomk", "atoml"))
            },
            batch_size=[2],
        )
        twice = dict(PARAMS, torsion_k=PARAMS["torsion_k"].repeat(2, 1))
        r0, _, k, residual = OneFourFold(OPLS, AMBER, coulomb=COULOMB).fold(frame, **twice)
        once_r0, _, once_k, _ = self.fold()
        torch.testing.assert_close(
            k[0] - twice["torsion_k"][0], 0.5 * (once_k[0] - PARAMS["torsion_k"][0])
        )
        torch.testing.assert_close(k[0], k[1])
        torch.testing.assert_close(r0, once_r0, rtol=1e-12, atol=0)
        assert residual.folded == 1

    def test_a_proper_row_over_a_missing_angle_is_refused(self) -> None:
        frame = chain()
        frame["angles"] = frame["angles"][:1]
        short = dict(PARAMS, angle_k=PARAMS["angle_k"][:1], angle_theta0=PARAMS["angle_theta0"][:1])
        with pytest.raises(ValueError, match="not a row of the frame"):
            OneFourFold(OPLS, AMBER, coulomb=COULOMB).fold(frame, **short)
