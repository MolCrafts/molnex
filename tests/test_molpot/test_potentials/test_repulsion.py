"""Tests for molpot.potentials.repulsion module."""

import math

import pytest
import torch

from molpot.potentials.repulsion import ZBLRepulsion

DT = torch.float64
BOTH = torch.tensor([[0, 1], [1, 0]])  # (E, 2): 0 -> 1 and 1 -> 0


@pytest.fixture
def zbl():
    """MACE's form at its foundation-model settings (p = 5)."""
    return ZBLRepulsion(exponent=5, dtype=DT)


def _r(value: float, n: int = 2) -> torch.Tensor:
    return torch.full((n,), value, dtype=DT)


class TestZBLRepulsion:
    def test_each_edge_puts_half_its_pair_on_its_source(self, zbl):
        """A bidirectional list sums to the pair; a single edge gives its source half."""
        z = torch.tensor([8, 1])
        both = zbl.atom_energy(_r(0.7), z, BOTH)
        one = zbl.atom_energy(_r(0.7, 1), z, torch.tensor([[0, 1]]))
        pair = zbl.pair_energy(_r(0.7, 1), z, torch.tensor([[0, 1]]))
        torch.testing.assert_close(both, torch.cat([0.5 * pair, 0.5 * pair]))
        torch.testing.assert_close(one, torch.cat([0.5 * pair, pair.new_zeros(1)]))

    def test_repulsive_and_stiffer_for_closer_and_heavier_nuclei(self, zbl):
        oo = torch.tensor([8, 8])
        close, far = zbl.pair_energy(_r(0.6), oo, BOTH), zbl.pair_energy(_r(1.1), oo, BOTH)
        light = zbl.pair_energy(_r(0.5), torch.tensor([1, 1]), BOTH)
        assert bool((far > 0).all()) and bool((close > far).all())
        assert bool((zbl.pair_energy(_r(0.5), oo, BOTH) > light).all())

    def test_vanishes_beyond_the_summed_covalent_radii(self, zbl):
        """H-H radii sum to 0.62 Å: nothing at 0.7 Å, whatever the model's cutoff."""
        assert float(zbl.pair_energy(_r(0.7), torch.tensor([1, 1]), BOTH).abs().max()) == 0.0

    def test_the_force_pushes_the_pair_apart(self, zbl):
        r = _r(0.8).requires_grad_()
        zbl.atom_energy(r, torch.tensor([8, 8]), BOTH).sum().backward()
        assert bool((r.grad < 0).all())

    def test_screening_is_frozen_unless_trainable(self, zbl):
        assert not any(p.requires_grad for p in zbl.parameters())
        trainable = ZBLRepulsion(trainable=True, dtype=DT)
        assert {"a_exp", "a_prefactor"} <= {n for n, _ in trainable.named_parameters()}

    def test_universal_is_lammps_pair_zbl_hand_value_for_h2(self):
        """½ k_e Z²/r φ(x) u(r / r_max) per direction, LAMMPS ``pair_zbl_const.h`` constants."""
        out = ZBLRepulsion.universal(r_max=4.0, dtype=DT).atom_energy(
            _r(0.5), torch.tensor([1, 1]), BOTH
        )
        x = 2.0 * 0.5 / 0.46850
        phi = sum(
            c * math.exp(d * x)
            for c, d in zip(
                (0.02817, 0.28022, 0.50986, 0.18175), (-0.20162, -0.40290, -0.94229, -3.19980)
            )
        )
        y = 0.5 / 4.0
        envelope = 1 - 28 * y**6 + 48 * y**7 - 21 * y**8
        expected = 0.5 * 14.399645 / 0.5 * phi * envelope
        torch.testing.assert_close(out, torch.tensor([expected, expected], dtype=DT))

    def test_universal_vanishes_at_r_max(self):
        out = ZBLRepulsion.universal(r_max=2.0, dtype=DT).atom_energy(
            _r(2.0, 1), torch.tensor([6, 8]), torch.tensor([[0, 1]])
        )
        torch.testing.assert_close(out, torch.zeros(2, dtype=DT))
