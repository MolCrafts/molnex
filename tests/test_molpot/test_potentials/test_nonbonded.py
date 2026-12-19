"""The ByteFF-Pol short-range pair styles against their closed forms."""

from __future__ import annotations

import math

import numpy as np
import torch

from molpot.potentials.nonbonded import PairChargeTransfer, PairDispDamped, PairRepExp
from tests.test_molpot.test_potentials.conftest import POS
from tests.test_molpot.test_potentials.test_pair import SPECIAL, pair_batch, weighted_pairs

EPS = torch.tensor([0.8, 1.2, 0.9, 1.1, 0.7, 1.0, 1.3, 0.6], dtype=torch.float64)
LAM = torch.tensor([10.0, 11.0, 12.0, 9.5, 10.5, 11.5, 12.5, 9.0], dtype=torch.float64)
RSTAR = torch.tensor([3.6, 3.3, 3.2, 3.1, 3.5, 3.4, 3.0, 3.7], dtype=torch.float64)
C6 = torch.tensor([300.0, 150.0, 90.0, 40.0, 250.0, 120.0, 80.0, 30.0], dtype=torch.float64)


def reference(pair_value) -> float:
    """Σ over each real pair once of ``w · pair_value(i, j, r)``."""
    total = 0.0
    for i, j, w in zip(*weighted_pairs(), strict=True):
        total += w * pair_value(i, j, float(np.linalg.norm(POS[i] - POS[j])))
    return total


def check_forces(potential, **params) -> None:
    """Autograd forces agree with central differences of the energy."""
    pos = pair_batch()["atoms", "pos"].clone().requires_grad_(True)

    def energy(x: torch.Tensor) -> torch.Tensor:
        batch = pair_batch()
        batch["atoms", "pos"] = x
        return potential.graph_energy(batch, **params).sum()

    assert torch.autograd.gradcheck(energy, (pos,))


class TestPairRepExp:
    def test_prices_the_closed_form(self):
        pot = PairRepExp(cutoff=math.inf, special=SPECIAL, s_rep=1.5).double()
        energy = pot.graph_energy(pair_batch(), eps_rep=EPS, lam_rep=LAM, r_star=RSTAR).sum()

        def pair(i: int, j: int, r: float) -> float:
            eps, lam = math.sqrt(EPS[i] * EPS[j]), math.sqrt(LAM[i] * LAM[j])
            rs = 0.5 * float(RSTAR[i] + RSTAR[j])
            return eps * math.exp(lam * (1.0 - r / rs)) + (1.5 / r) ** 12

        assert math.isclose(float(energy), reference(pair), rel_tol=1e-12)

    def test_forces_are_the_energy_gradient(self):
        check_forces(
            PairRepExp(cutoff=math.inf, special=SPECIAL).double(),
            eps_rep=EPS,
            lam_rep=LAM,
            r_star=RSTAR,
        )


class TestPairDispDamped:
    def test_prices_the_closed_form(self):
        pot = PairDispDamped(cutoff=math.inf, special=SPECIAL, s_disp=120.0, dtype=torch.float64)
        energy = pot.graph_energy(pair_batch(), c6=C6, r_star=RSTAR).sum()

        def pair(i: int, j: int, r: float) -> float:
            rs = 0.5 * float(RSTAR[i] + RSTAR[j])
            return -math.sqrt(C6[i] * C6[j]) / (120.0 * rs**6 + r**6)

        assert math.isclose(float(energy), reference(pair), rel_tol=1e-12)

    def test_damping_strength_is_learnable(self):
        pot = PairDispDamped(cutoff=math.inf, special=SPECIAL, dtype=torch.float64)
        pot.graph_energy(pair_batch(), c6=C6, r_star=RSTAR).sum().backward()
        assert pot.log_s_disp.grad is not None and float(pot.log_s_disp.grad) != 0.0

    def test_forces_are_the_energy_gradient(self):
        pot = PairDispDamped(cutoff=math.inf, special=SPECIAL, s_disp=0.5, dtype=torch.float64)
        check_forces(pot, c6=C6, r_star=RSTAR)


class TestPairChargeTransfer:
    def test_prices_the_closed_form(self):
        pot = PairChargeTransfer(cutoff=math.inf, special=SPECIAL).double()
        lam = LAM / 10.0
        energy = pot.graph_energy(pair_batch(), eps_ct=EPS, lam_ct=lam, r_star=RSTAR).sum()

        def pair(i: int, j: int, r: float) -> float:
            eps, la = math.sqrt(EPS[i] * EPS[j]), math.sqrt(lam[i] * lam[j])
            rs = 0.5 * float(RSTAR[i] + RSTAR[j])
            return -eps * r**-4 * math.exp(-((la * r / rs) ** 3))

        assert math.isclose(float(energy), reference(pair), rel_tol=1e-12)

    def test_forces_are_the_energy_gradient(self):
        pot = PairChargeTransfer(cutoff=math.inf, special=SPECIAL).double()
        check_forces(pot, eps_ct=EPS, lam_ct=LAM / 10.0, r_star=RSTAR)
