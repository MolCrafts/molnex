"""ConformerObjective: relative energies, label-only low-energy weights."""

from __future__ import annotations

import math

import pytest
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


def _with_charges(b, seed=0):
    """Neutral random charges per molecule and every live conformer's exact dipole as the label."""
    topo = b["topology", "atoms"]
    B = b["topology", "graphs"].batch_size[0]
    mask = topo["mask"].to(torch.float64).view(B, -1)
    q = torch.randn(mask.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    q = (q - (q * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)) * mask
    topo["charge"] = q.reshape(-1)
    K = b["graphs"].batch_size[0] // B
    pos = b["atoms", "pos"].view(B, K, -1, 3)
    b["graphs", "dipole_ref"] = torch.einsum("ba,bkax->bkx", q, pos).reshape(B * K, 3)
    return b


class TestConformerObjectiveDipole:
    kwargs = dict(energy_scale=1.0, force_scale=1.0, kT=2.5, dipole_weight=1.0)

    def test_zero_when_charges_give_the_label(self, conformer_arrays):
        b = _with_charges(_batch(conformer_arrays))
        loss, metrics = ConformerObjective(**self.kwargs)(b)
        assert float(metrics["dipole_rmse"]) < 1e-10 and float(loss) < 1e-18

    def test_error_is_the_dipole_difference_over_the_scale(self, conformer_arrays):
        b = _with_charges(_batch(conformer_arrays))
        b["graphs", "dipole_ref"] = b["graphs", "dipole_ref"] + torch.tensor(
            [0.3, 0.0, 0.4], dtype=torch.float64
        )
        loss, metrics = ConformerObjective(**(self.kwargs | {"dipole_scale": 0.5}))(b)
        assert abs(float(metrics["dipole_rmse"]) - 0.5) < 1e-12
        assert abs(float(loss) - 1.0) < 1e-12

    def test_missing_labels_and_ions_carry_no_loss_and_no_nan(self, conformer_arrays):
        b = _with_charges(_batch(conformer_arrays))
        B = b["topology", "graphs"].batch_size[0]
        ref = b["graphs", "dipole_ref"].view(B, -1, 3).clone()
        ref[0] = float("nan")  # molecule 0: no label
        b["graphs", "dipole_ref"] = ref.reshape(-1, 3) + 1.0  # every label off by 1 in x, y, z
        q = b["topology", "atoms", "charge"].view(B, -1).clone()
        q[1] = q[1] + b["topology", "atoms", "mask"].view(B, -1)[1].to(
            q.dtype
        )  # molecule 1: an ion
        charge = q.reshape(-1).requires_grad_(True)
        b["topology", "atoms", "charge"] = charge
        loss, metrics = ConformerObjective(**self.kwargs)(b)
        loss.backward()
        assert float(loss) < 1e-20 and float(metrics["dipole_rmse"]) == 0.0
        assert torch.isfinite(charge.grad).all()

    def test_off_by_default(self, conformer_arrays):
        _, metrics = ConformerObjective(energy_scale=1.0, force_scale=1.0, kT=2.5)(
            _batch(conformer_arrays)
        )
        assert "dipole_rmse" not in metrics


class TestConformerObjectiveAnchors:
    kwargs = dict(energy_scale=1.0, force_scale=1.0, kT=2.5, prior_weight=0.0)

    def test_charge_anchor_is_the_error_over_the_scale_and_skips_missing(self, conformer_arrays):
        b = _with_charges(_batch(conformer_arrays))
        topo = b["topology", "atoms"]
        live = topo["mask"]
        anchor = topo["charge"] + 0.05
        anchor[live.nonzero()[0, 0]] = float("nan")  # one atom without a label
        topo["am1bcc_charge"] = torch.where(live, anchor, torch.nan)
        objective = ConformerObjective(**self.kwargs, charge_anchor_weight=2.0)
        loss, metrics = objective(b)
        assert float(metrics["charge_anchor_rmse"]) == pytest.approx(0.05, rel=1e-9)
        assert float(loss) == pytest.approx(2.0 * (0.05 / 0.1) ** 2, rel=1e-9)

    def test_charge_anchor_off_by_default(self, conformer_arrays):
        _, metrics = ConformerObjective(**self.kwargs)(_with_charges(_batch(conformer_arrays)))
        assert "charge_anchor_rmse" not in metrics

    def test_prior_reads_a_per_atom_reference_and_ignores_nan(self, conformer_arrays):
        b = _batch(conformer_arrays)
        topo = b["topology", "atoms"]
        e = torch.full_like(topo["sigma"], math.e)
        topo["gaff2_sigma"] = torch.where(topo["mask"], e, torch.nan)
        objective = ConformerObjective(
            energy_scale=1.0,
            force_scale=1.0,
            kT=2.5,
            prior_weight=1.0,
            prior=(("sigma", "gaff2_sigma"),),
        )
        loss, metrics = objective(b)
        assert float(metrics["prior"]) == pytest.approx(1.0, rel=1e-12)  # log(1/e)² on live atoms
        assert torch.isfinite(loss)
