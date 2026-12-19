"""Thole-damped induced dipoles: the dense per-graph solve against an explicit reference."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from molix.compile import Compiler
from molpot.potentials.polarization import Polarization
from tests.test_molpot.test_potentials.conftest import POS
from tests.test_molpot.test_potentials.test_pair import PAIRS, pair_batch

Q = torch.tensor([0.3, -0.2, 0.1, -0.2, -0.1, 0.25, -0.3, 0.15], dtype=torch.float64)
ALPHA = torch.tensor([1.2, 0.9, 1.5, 0.6, 1.0, 1.4, 0.8, 1.1], dtype=torch.float64)
SPECIAL = (0.0, 0.0, 0.5)
K = 332.0637141491396


def polar_batch(mask: list[bool] | None = None):
    """The two chains with ``atoms.mask``."""
    batch = pair_batch()
    batch["atoms", "mask"] = torch.tensor(mask or [True] * 8)
    return batch


def reference(atoms: list[int], a: float = 0.39) -> float:
    """``−½ k μ·E`` of one graph over *atoms*, assembled atom by atom."""
    weights = {(i, j): (1.0, *SPECIAL)[c] for i, j, c in PAIRS}
    weights.update({(j, i): w for (i, j), w in weights.items()})
    n = len(atoms)
    field = np.zeros(3 * n)
    matrix = np.zeros((3 * n, 3 * n))
    for m, i in enumerate(atoms):
        matrix[3 * m : 3 * m + 3, 3 * m : 3 * m + 3] = np.eye(3) / float(ALPHA[i])
        for k, j in enumerate(atoms):
            if i == j:
                continue
            d = POS[i] - POS[j]
            r = float(np.linalg.norm(d))
            u3 = r**3 / math.sqrt(float(ALPHA[i] * ALPHA[j]))
            lam3 = 1.0 - math.exp(-a * u3)
            lam5 = 1.0 - (1.0 + a * u3) * math.exp(-a * u3)
            field[3 * m : 3 * m + 3] += weights.get((i, j), 1.0) * lam3 * float(Q[j]) * d / r**3
            t = (3.0 * lam5 * np.outer(d, d) - lam3 * r**2 * np.eye(3)) / r**5
            matrix[3 * m : 3 * m + 3, 3 * k : 3 * k + 3] = -t
    mu = np.linalg.solve(matrix, field)
    return -0.5 * K * float(mu @ field)


class TestPolarization:
    def test_matches_the_explicit_assembly(self):
        pot = Polarization(special=SPECIAL, dtype=torch.float64)
        energy = pot.graph_energy(polar_batch(), charge=Q, alpha=ALPHA)
        expected = [reference([0, 1, 2, 3]), reference([4, 5, 6, 7])]
        assert torch.allclose(energy, torch.tensor(expected, dtype=torch.float64), rtol=1e-12)

    def test_a_dead_atom_is_absent(self):
        pot = Polarization(special=SPECIAL, dtype=torch.float64)
        energy = pot.graph_energy(polar_batch([True] * 7 + [False]), charge=Q, alpha=ALPHA)
        assert math.isclose(float(energy[1]), reference([4, 5, 6]), rel_tol=1e-12)

    def test_far_charge_polarizes_an_atom_as_alpha_q2_over_r4(self):
        """One charge, one polarizable atom far apart: ``U → −½ k α q² / r⁴``."""
        r = 40.0
        batch = polar_batch()
        pos = torch.zeros(8, 3, dtype=torch.float64)
        pos[1, 0], pos[2, 0], pos[3, 0] = r, 2 * r, 3 * r
        pos[4:] = pos[:4] + 500.0
        batch["atoms", "pos"] = pos
        batch["pairs", "relation"] = torch.zeros_like(batch["pairs", "relation"])
        charge = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float64)
        alpha = torch.tensor([1e-9, 2.0, 1e-9, 1e-9, 1, 1, 1, 1], dtype=torch.float64)
        pot = Polarization(special=SPECIAL, dtype=torch.float64)
        energy = pot.graph_energy(batch, charge=charge, alpha=alpha)
        assert math.isclose(float(energy[0]), -0.5 * K * 2.0 / r**4, rel_tol=1e-6)

    def test_gradients_are_exact(self):
        pot = Polarization(special=SPECIAL, dtype=torch.float64)
        pos = polar_batch()["atoms", "pos"].clone().requires_grad_(True)
        charge, alpha = Q.clone().requires_grad_(True), ALPHA.clone().requires_grad_(True)

        def energy(x, q, a):
            batch = polar_batch()
            batch["atoms", "pos"] = x
            return pot.graph_energy(batch, charge=q, alpha=a)

        assert torch.autograd.gradcheck(energy, (pos, charge, alpha))
        assert torch.autograd.gradgradcheck(energy, (pos, charge, alpha))

    def test_many_body_pair_energy_is_refused(self):
        with pytest.raises(TypeError, match="many-body"):
            Polarization().pair_energy(polar_batch())


@pytest.mark.slow
class TestPolarizationCompile:
    def test_energy_and_forces_compile_without_breaks(self):
        pot = Polarization(special=SPECIAL, dtype=torch.float64)

        def forces(x: torch.Tensor) -> torch.Tensor:
            batch = polar_batch()
            batch["atoms", "pos"] = x
            energy = pot.graph_energy(batch, charge=Q, alpha=ALPHA).sum()
            return torch.autograd.grad(energy, x, create_graph=True)[0]

        report = Compiler.explain(forces, POS_T.clone().requires_grad_(True))
        assert (report.graph_count, report.graph_break_count) == (1, 0), report


POS_T = torch.tensor(POS)
