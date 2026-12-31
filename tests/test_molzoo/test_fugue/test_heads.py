"""Fugue's bounded output maps and heads that start on their references."""

from __future__ import annotations

import torch

from molzoo.fugue.heads import LogisticInterval, SymmetricBound


class TestLogisticInterval:
    def test_reference_at_zero_and_bounds(self):
        m = LogisticInterval(50.0, 180.0, 109.47, gain=0.3)
        assert abs(float(m(torch.zeros(1))) - 109.47) < 1e-4
        assert 50.0 < float(m(torch.tensor([-1e3]))) + 1e-6
        assert float(m(torch.tensor([1e3]))) <= 180.0


class TestSymmetricBound:
    def test_zero_slope_one_and_saturation(self):
        m = SymmetricBound(6.0)
        x = torch.tensor([0.0, 1e-4, 1e4])
        y = m(x)
        assert (
            float(y[0]) == 0.0 and abs(float(y[1]) - 1e-4) < 1e-9 and abs(float(y[2]) - 6.0) < 1e-6
        )


class TestHeadsAtInit:
    def test_unperturbed_heads_sit_on_references(self, small_spec, batch):
        from molzoo.fugue import Fugue

        torch.manual_seed(0)
        model = Fugue(small_spec, dtype=torch.float64)
        topo = batch["topology"]
        from molrep.encoders.covalent_graph import CovalentGraphEncoder

        features = CovalentGraphEncoder.forward(model, topo)
        bond = model.bond_head.predict(features, topo, model.bond)
        Z = topo["atoms", "Z"].long()
        index = topo["bonds", "bond_index"].long()
        r_ref = (
            model.bond_head.covalent_radius[Z[index[0]]]
            + model.bond_head.covalent_radius[Z[index[1]]]
        )
        assert torch.allclose(bond["r0"], r_ref)
        assert torch.allclose(bond["k"], torch.full_like(bond["k"], small_spec.heads.bond_k_ref))
        proper = model.proper_head.predict(features, topo, model.proper)
        assert float(proper["k"].abs().max()) == 0.0
        charge = model.charge_head.predict(features, topo, model.coulomb)["charge"]
        # Small but not zero: q = 0 is a stationary point of the Coulomb energy.
        assert 0.0 < float(charge.abs().max()) < 0.2

    def test_the_coulomb_energy_reaches_the_charge_head_at_start(self, small_spec, batch):
        from molzoo.fugue import Fugue

        torch.manual_seed(0)
        model = Fugue(small_spec, dtype=torch.float64)
        out = model.energy(batch.clone())
        (grad,) = torch.autograd.grad(
            out["graphs", "energy_coulomb"].sum(), model.charge_head.out[-1].weight
        )
        assert float(grad.abs().max()) > 0.0
