"""A style term is a ``molix.autograd.Potential``: energies from the frame's parameter columns."""

from __future__ import annotations

import math

import pytest
import torch

from molpot.potentials.bond import BondHarmonic
from molpot.potentials.nonbonded import PairChargeTransfer
from molpot.potentials.pair import LJCut
from tests.test_molpot.test_potentials.conftest import chain_batch
from tests.test_molpot.test_potentials.test_pair import EPS, SIG, SPECIAL, pair_batch

DTYPE = torch.float64


def _bond_columns(batch) -> dict[str, torch.Tensor]:
    n = batch["bonds"].batch_size[0]
    return {
        "k": torch.linspace(250.0, 350.0, n, dtype=DTYPE),
        "r0": torch.linspace(1.3, 1.6, n, dtype=DTYPE),
    }


class TestBondedPotential:
    def test_energy_reads_the_frame_columns_and_writes_both_energies(self):
        batch = chain_batch()
        params = _bond_columns(batch)
        for name, value in params.items():
            batch["bonds", name] = value
        bond = BondHarmonic()
        out = bond.energy(batch.clone())
        torch.testing.assert_close(out["graphs", "energy"], bond.graph_energy(batch, **params))
        graphs = torch.zeros(2, dtype=DTYPE).index_add(
            0, batch["atoms", "batch"], out["atoms", "energy"]
        )
        torch.testing.assert_close(graphs, out["graphs", "energy"])

    def test_a_term_with_no_parameters_anywhere_is_refused_by_name(self):
        with pytest.raises(ValueError, match=r"\['k', 'r0'\]"):
            BondHarmonic().energy(chain_batch())

    @pytest.mark.slow
    def test_energy_is_one_graph(self):
        from molix.compile import Compiler

        batch = chain_batch()
        for name, value in _bond_columns(batch).items():
            batch["bonds", name] = value
        explanation = Compiler.explain(BondHarmonic().energy, batch)
        assert (explanation.graph_count, explanation.graph_break_count) == (1, 0), (
            explanation.break_sites
        )


class TestPairPotential:
    def test_forward_is_the_derivative_of_the_energy(self):
        batch = pair_batch()
        batch["atoms", "epsilon"] = torch.tensor(EPS, dtype=DTYPE)
        batch["atoms", "sigma"] = torch.tensor(SIG, dtype=DTYPE)
        lj = LJCut(cutoff=10.0, special=SPECIAL, wrt=("atoms.pos",))
        out = lj(batch.clone())
        pos = batch["atoms", "pos"].clone().requires_grad_(True)
        probe = batch.clone()
        probe["atoms", "pos"] = pos
        (grad,) = torch.autograd.grad(lj.graph_energy(probe).sum(), pos)
        torch.testing.assert_close(out["atoms", "forces"], -grad)

    def test_unpriced_rows_of_an_unbounded_style_carry_no_nan_gradient(self):
        # pair_batch lists both orientations; the j > i rows are not priced.
        ct = PairChargeTransfer(cutoff=math.inf, special=SPECIAL).double()
        n = pair_batch()["atoms"].batch_size[0]
        params = {
            k: torch.full((n,), v, dtype=DTYPE, requires_grad=True)
            for k, v in (("eps_ct", 1.0), ("lam_ct", 1.0), ("r_star", 3.0))
        }
        ct.graph_energy(pair_batch(), **params).sum().backward()
        assert all(bool(torch.isfinite(p.grad).all()) for p in params.values())
