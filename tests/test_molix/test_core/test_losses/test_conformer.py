"""ConformerObjective: relative energies, label-only low-energy weights."""

from __future__ import annotations

import torch

from molix.core.losses.conformer import ConformerObjective
from molix.data.conformer_store import ConformerStore, StoreCapacity


def _batch(arrays):
    store = ConformerStore(
        arrays, StoreCapacity.covering(arrays), conformers=3, device="cpu", dtype=torch.float64
    )
    molecules = torch.tensor([0, 2])
    local, live = store.sample_conformers(molecules, torch.Generator().manual_seed(0))
    b = store.batch(molecules, local, live)
    b["graphs", "energy"] = (b["graphs", "energy_ref"] - 1000.0).clone()
    b["atoms", "forces"] = b["atoms", "forces_ref"].clone()
    topo = b["topology", "atoms"]
    for name in ("sigma", "epsilon", "sigma_ref", "epsilon_ref"):
        topo[name] = torch.ones(topo.batch_size[0], dtype=torch.float64)
    return b


class TestConformerObjective:
    def test_zero_when_prediction_is_label_up_to_a_constant(self, conformer_arrays):
        b = _batch(conformer_arrays)
        loss, metrics = ConformerObjective(energy_scale=1.0, force_scale=1.0, kT=2.5)(b)
        assert float(loss) < 1e-20 and float(metrics["energy_rmse"]) < 1e-10

    def test_energy_error_is_relative(self, conformer_arrays):
        b = _batch(conformer_arrays)
        b["graphs", "energy"] = b["graphs", "energy"] + 7.0
        loss, _ = ConformerObjective(energy_scale=1.0, force_scale=1.0, kT=2.5)(b)
        assert float(loss) < 1e-20

    def test_low_energy_weight_reads_labels_only(self, conformer_arrays):
        b = _batch(conformer_arrays)
        e = b["graphs", "energy"].clone().requires_grad_(True)
        b["graphs", "energy"] = e
        f = (b["atoms", "forces"] + 0.1).requires_grad_(True)
        b["atoms", "forces"] = f
        objective = ConformerObjective(
            energy_scale=1.0,
            force_scale=1.0,
            kT=2.5,
            energy_weight=0.0,
            force_weight=0.0,
            low_energy_weight=1.0,
        )
        loss, _ = objective(b)
        loss.backward()
        assert e.grad is None or float(e.grad.abs().max()) == 0.0
        assert float(f.grad.abs().max()) > 0.0

    def test_force_error_metric(self, conformer_arrays):
        b = _batch(conformer_arrays)
        b["atoms", "forces"] = b["atoms", "forces"] + 0.5
        _, metrics = ConformerObjective(energy_scale=1.0, force_scale=1.0, kT=2.5)(b)
        assert abs(float(metrics["force_mae"]) - 0.5) < 1e-12

    def test_the_prior_reads_the_columns_it_is_given(self, conformer_arrays):
        b = _batch(conformer_arrays)
        topo = b["topology", "atoms"]
        topo["volume_ratio"] = torch.full_like(topo["sigma"], torch.e)
        topo["volume_ratio_ref"] = torch.ones_like(topo["sigma"])
        objective = ConformerObjective(
            energy_scale=1.0,
            force_scale=1.0,
            kT=2.5,
            prior_weight=1.0,
            prior=(("volume_ratio", "volume_ratio_ref"),),
        )
        loss, metrics = objective(b)
        assert abs(float(metrics["prior"]) - 1.0) < 1e-12

    def test_each_molecule_is_divided_by_its_own_source_scale(self, conformer_arrays):
        b = _batch(conformer_arrays)
        b["atoms", "forces"] = b["atoms", "forces"] + 0.5
        b["topology", "graphs", "source"] = torch.tensor([0, 1])
        kwargs = dict(
            energy_scale=(1.0, 1.0),
            kT=2.5,
            energy_weight=0.0,
            force_weight=1.0,
            low_energy_weight=0.0,
        )
        one, _ = ConformerObjective(force_scale=(1.0, 1.0), **kwargs)(b)
        split, _ = ConformerObjective(force_scale=(1.0, 2.0), **kwargs)(b)
        # Every molecule carries the same 0.5 error: halving one of two
        # molecules' weight to a quarter leaves (1 + 1/4) / 2 of the loss.
        assert torch.isclose(split, one * 0.625)
