"""The objective of a force field trained on molecules with K conformers each.

Reads a :class:`~molix.data.conformer_store.ConformerStore` batch after the
model's forward: predicted ``graphs.energy`` / ``atoms.forces`` beside the
labels ``graphs.energy_ref`` / ``atoms.forces_ref``, the live masks, and
``graphs.energy_above_min`` (the label energy above the molecule's lowest
conformer, from labels only).

``L = w_E · L_E + w_F · L_F + w_low · L_low + λ · L_prior + w_μ · L_μ + w_q · L_q`` with,
per molecule and then averaged over molecules (every molecule weighs the same):

* ``L_E`` — the squared error of the relative energy: prediction and label
  each minus their mean over the molecule's live conformer slots, divided by
  the square of the energy scale of the molecule's source;
* ``L_F`` — the mean squared force-component error over the molecule's live
  atoms and conformers, divided by the square of its source's force scale;
* ``L_low`` — the same per-conformer force error, weighted by
  ``w = exp(−(E_ref − E_ref,min) / kT)`` normalised over the molecule's live
  slots and divided like ``L_F``. ``w`` reads labels only: it carries no
  gradient and never depends on the prediction;
* ``L_prior`` — the mean over live atoms of ``Σ log(p/p_ref)²`` over the
  prior's parameter columns (default the Lennard-Jones ``σ`` and ``ε``): the
  unconstrained coordinates of the head windows, pulling weakly identified
  nonbonded parameters back to their references. A reference column may be a
  per-atom label (GAFF2 ``σ`` / ``ε`` of a pretraining stage) with NaN where
  an atom has none; those atoms add nothing;
* ``L_μ`` — the mean over a molecule's live conformers of ``|μ − μ_ref|²``,
  ``μ = Σᵢ qᵢ rᵢ`` from the predicted ``topology.atoms.charge`` and each
  conformer's positions, divided by the square of the dipole scale and
  averaged over the molecules that carry it: neutral ones (the dipole of an
  ion depends on the origin) whose reference ``graphs.dipole_ref`` is finite.
  A molecular dipole is an observable, so it constrains the latent charges
  without per-atom charge labels;
* ``L_q`` — the mean over live atoms with a finite anchor of
  ``((q − q_anchor) / s_q)²``: an initial-guess charge set (AM1-BCC) a
  pretraining stage starts the latent charges from. It is a stage's term, not a
  label: the stage after it drops it (``w_q = 0``) and the charges are free.

The scales are per source (``topology.graphs.source``, the index into the
store's sorted source names), so sources whose labels differ in spread — near-
equilibrium torsion scans beside high-temperature conformers — each enter at
their own relative error; one value serves a single-source store.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDictBase
from torch import nn

__all__ = ["ConformerObjective"]


class ConformerObjective(nn.Module):
    """Relative-energy, force and low-energy-force loss with a Lennard-Jones prior.

    Args:
        energy_scale: kcal/mol, the relative-energy spread of each source of
            the training store, in its ``sources`` order (one value for a
            single-source store).
        force_scale: kcal/(mol·Å), each source's force-component RMS, likewise.
        kT: kcal/mol, the temperature of the low-energy weight.
        energy_weight: ``w_E``.
        force_weight: ``w_F``.
        low_energy_weight: ``w_low``.
        prior_weight: ``λ``.
        prior: ``(parameter, reference)`` column pairs of ``topology.atoms``
            the prior reads.
        dipole_weight: ``w_μ``; at 0 the term is not built.
        dipole_scale: e·Å, the dipole error that weighs one.
        charge_anchor_weight: ``w_q``; at 0 the term is not built.
        charge_anchor: ``(parameter, anchor)`` columns of ``topology.atoms``.
        charge_anchor_scale: e, the charge error that weighs one.

    ``forward(frame)`` returns ``(loss, metrics)``; ``metrics`` are detached
    scalars in kcal/mol and kcal/(mol·Å): the per-molecule mean of the relative
    energy MAE and RMSE and the force-component MAE and RMSE.
    """

    def __init__(
        self,
        *,
        energy_scale: float | Sequence[float],
        force_scale: float | Sequence[float],
        kT: float,
        energy_weight: float = 0.30,
        force_weight: float = 0.35,
        low_energy_weight: float = 0.35,
        prior_weight: float = 1e-3,
        prior: tuple[tuple[str, str], ...] = (("sigma", "sigma_ref"), ("epsilon", "epsilon_ref")),
        dipole_weight: float = 0.0,
        dipole_scale: float = 1.0,
        charge_anchor_weight: float = 0.0,
        charge_anchor: tuple[str, str] = ("charge", "am1bcc_charge"),
        charge_anchor_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_scale",
            torch.as_tensor(energy_scale, dtype=torch.float64).reshape(-1),
            persistent=False,
        )
        self.register_buffer(
            "force_scale",
            torch.as_tensor(force_scale, dtype=torch.float64).reshape(-1),
            persistent=False,
        )
        self.kT = float(kT)
        self.energy_weight = float(energy_weight)
        self.force_weight = float(force_weight)
        self.low_energy_weight = float(low_energy_weight)
        self.prior_weight = float(prior_weight)
        self.prior = prior
        self.dipole_weight = float(dipole_weight)
        self.dipole_scale = float(dipole_scale)
        self.charge_anchor_weight = float(charge_anchor_weight)
        self.charge_anchor = charge_anchor
        self.charge_anchor_scale = float(charge_anchor_scale)

    def forward(self, frame: TensorDictBase) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        graphs, atoms = frame["graphs"], frame["atoms"]
        n_molecules = frame["topology", "graphs"].batch_size[0]
        live = graphs["mask"].view(n_molecules, -1)
        n_conformers = live.shape[1]
        slot = live.to(graphs["energy"].dtype)
        count = slot.sum(1).clamp_min(1.0)

        def centred(e: torch.Tensor) -> torch.Tensor:
            e = e.view(n_molecules, n_conformers)
            return e - (e * slot).sum(1, keepdim=True) / count[:, None]

        pred = graphs["energy"]
        # The labels are float64 (differences of numbers near 10⁵ kcal/mol);
        # the relative label is formed in float64, then cast.
        ref = centred(graphs["energy_ref"]).to(pred.dtype)
        e_err = (centred(pred) - ref) * slot
        source = frame["topology", "graphs", "source"]
        e_scale = self.energy_scale.to(pred.dtype)[source]  # (B,)
        f_scale = self.force_scale.to(pred.dtype)[source]  # (B,)
        sq_e_mol = e_err.square().sum(1) / count  # (B,)
        sq_e = sq_e_mol.mean()

        atom_mask = atoms["mask"].to(pred.dtype).view(n_molecules, n_conformers, -1)
        f_err = (atoms["forces"] - atoms["forces_ref"]).view(n_molecules, n_conformers, -1, 3)
        per_atom = f_err.square().sum(-1) * atom_mask  # (B, K, A)
        atoms_per_slot = atom_mask.sum(-1).clamp_min(1.0)  # (B, K)
        per_conf = per_atom.sum(-1) / (3.0 * atoms_per_slot)  # (B, K)
        sq_f_mol = (per_conf * slot).sum(1) / count  # (B,)
        sq_f = sq_f_mol.mean()

        above = graphs["energy_above_min"].view(n_molecules, n_conformers).to(pred.dtype)
        weight = torch.exp(-above / self.kT) * slot
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-30)
        sq_low_mol = (weight * per_conf).sum(1)  # (B,)
        sq_low = sq_low_mol.mean()

        topo = frame["topology", "atoms"]
        topo_mask = topo["mask"].to(pred.dtype)
        squared = sum(self._log_ratio(topo[name], topo[ref]) for name, ref in self.prior)
        prior = (squared * topo_mask).sum() / topo_mask.sum()

        loss = (
            self.energy_weight * (sq_e_mol / e_scale.square()).mean()
            + self.force_weight * (sq_f_mol / f_scale.square()).mean()
            + self.low_energy_weight * (sq_low_mol / f_scale.square()).mean()
            + self.prior_weight * prior
        )
        dipole_metrics: dict[str, torch.Tensor] = {}
        if self.dipole_weight > 0.0:  # construction-time choice
            sq_mu, rmse_mu = self._dipole(frame, n_molecules, n_conformers, live)
            loss = loss + self.dipole_weight * sq_mu / self.dipole_scale**2
            dipole_metrics["dipole_rmse"] = rmse_mu
        if self.charge_anchor_weight > 0.0:  # construction-time choice
            name, anchor = self.charge_anchor
            q, q_ref = topo[name], topo[anchor].to(topo[name].dtype)
            valid = topo["mask"] & torch.isfinite(q_ref)
            diff = torch.where(valid, q - torch.where(valid, q_ref, q), 0.0)
            sq_q = diff.square().sum() / valid.sum().clamp_min(1)
            loss = loss + self.charge_anchor_weight * sq_q / self.charge_anchor_scale**2
            dipole_metrics["charge_anchor_rmse"] = sq_q.sqrt().detach()
        f_abs = (f_err.abs().sum(-1) * atom_mask).sum(-1) / (3.0 * atoms_per_slot)
        metrics = {
            "energy_mae": ((e_err.abs().sum(1) / count).mean()).detach(),
            "energy_rmse": sq_e.sqrt().detach(),
            "force_mae": (((f_abs * slot).sum(1) / count).mean()).detach(),
            "force_rmse": sq_f.sqrt().detach(),
            "low_energy_force_rmse": sq_low.sqrt().detach(),
            "prior": prior.detach(),
            **dipole_metrics,
        }
        return loss, metrics

    @staticmethod
    def _log_ratio(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """``log(p/p_ref)²`` per atom, 0 where the reference is NaN (no label)."""
        reference = reference.to(value.dtype)
        known = torch.isfinite(reference)
        return torch.where(
            known, torch.log(value / torch.where(known, reference, value)), 0.0
        ).square()

    @staticmethod
    def _dipole(
        frame: TensorDictBase, n_molecules: int, n_conformers: int, live: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``L_μ`` before its scale and weight, and the dipole RMSE (e·Å, detached)."""
        topo = frame["topology", "atoms"]
        mask = topo["mask"].to(topo["charge"].dtype).view(n_molecules, -1)
        q = topo["charge"].view(n_molecules, -1) * mask  # (B, A)
        pos = frame["atoms", "pos"].view(n_molecules, n_conformers, -1, 3)
        mu = torch.einsum("ba,bkax->bkx", q, pos)  # (B, K, 3)
        ref = frame["graphs", "dipole_ref"].view(n_molecules, n_conformers, 3).to(mu.dtype)
        neutral = q.sum(1).abs() < 1e-3  # (B,)
        valid = live & torch.isfinite(ref).all(-1) & neutral[:, None]  # (B, K)
        # NaN references are replaced before the subtraction: NaN · 0 is NaN.
        ref = torch.where(valid[..., None], ref, mu.detach())
        slot = valid.to(mu.dtype)
        per_mol = ((mu - ref).square().sum(-1) * slot).sum(1) / slot.sum(1).clamp_min(1.0)
        carried = (slot.sum(1) > 0).to(mu.dtype)
        sq = (per_mol * carried).sum() / carried.sum().clamp_min(1.0)
        return sq, sq.sqrt().detach()
