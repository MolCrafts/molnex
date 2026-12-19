"""The objective of a force field trained on molecules with K conformers each.

Reads a :class:`~molix.data.conformer_store.ConformerStore` batch after the
model's forward: predicted ``graphs.energy`` / ``atoms.forces`` beside the
labels ``graphs.energy_ref`` / ``atoms.forces_ref``, the live masks, and
``graphs.energy_above_min`` (the label energy above the molecule's lowest
conformer, from labels only).

``L = w_E · L_E + w_F · L_F + w_low · L_low + λ · L_prior`` with, per molecule
and then averaged over molecules (every molecule weighs the same):

* ``L_E`` — the squared error of the relative energy: prediction and label
  each minus their mean over the molecule's live conformer slots, divided by
  ``energy_scale²``;
* ``L_F`` — the mean squared force-component error over the molecule's live
  atoms and conformers, divided by ``force_scale²``;
* ``L_low`` — the same per-conformer force error, weighted by
  ``w = exp(−(E_ref − E_ref,min) / kT)`` normalised over the molecule's live
  slots. ``w`` reads labels only: it carries no gradient and never depends on
  the prediction;
* ``L_prior`` — the mean over live atoms of ``Σ log(p/p_ref)²`` over the
  prior's parameter columns (default the Lennard-Jones ``σ`` and ``ε``): the
  unconstrained coordinates of the head windows, pulling weakly identified
  nonbonded parameters back to their references.
"""

from __future__ import annotations

import torch
from tensordict import TensorDictBase
from torch import nn

__all__ = ["ConformerObjective"]


class ConformerObjective(nn.Module):
    """Relative-energy, force and low-energy-force loss with a Lennard-Jones prior.

    Args:
        energy_scale: kcal/mol, the training split's relative-energy spread.
        force_scale: kcal/(mol·Å), the training split's force-component RMS.
        kT: kcal/mol, the temperature of the low-energy weight.
        energy_weight: ``w_E``.
        force_weight: ``w_F``.
        low_energy_weight: ``w_low``.
        prior_weight: ``λ``.
        prior: ``(parameter, reference)`` column pairs of ``topology.atoms``
            the prior reads.

    ``forward(frame)`` returns ``(loss, metrics)``; ``metrics`` are detached
    scalars in kcal/mol and kcal/(mol·Å): the per-molecule mean of the relative
    energy MAE and RMSE and the force-component MAE and RMSE.
    """

    def __init__(
        self,
        *,
        energy_scale: float,
        force_scale: float,
        kT: float,
        energy_weight: float = 0.30,
        force_weight: float = 0.35,
        low_energy_weight: float = 0.35,
        prior_weight: float = 1e-3,
        prior: tuple[tuple[str, str], ...] = (("sigma", "sigma_ref"), ("epsilon", "epsilon_ref")),
    ) -> None:
        super().__init__()
        self.energy_scale = float(energy_scale)
        self.force_scale = float(force_scale)
        self.kT = float(kT)
        self.energy_weight = float(energy_weight)
        self.force_weight = float(force_weight)
        self.low_energy_weight = float(low_energy_weight)
        self.prior_weight = float(prior_weight)
        self.prior = prior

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
        sq_e = (e_err.square().sum(1) / count).mean()

        atom_mask = atoms["mask"].to(pred.dtype).view(n_molecules, n_conformers, -1)
        f_err = (atoms["forces"] - atoms["forces_ref"]).view(n_molecules, n_conformers, -1, 3)
        per_atom = f_err.square().sum(-1) * atom_mask  # (B, K, A)
        atoms_per_slot = atom_mask.sum(-1).clamp_min(1.0)  # (B, K)
        per_conf = per_atom.sum(-1) / (3.0 * atoms_per_slot)  # (B, K)
        sq_f = ((per_conf * slot).sum(1) / count).mean()

        above = graphs["energy_above_min"].view(n_molecules, n_conformers).to(pred.dtype)
        weight = torch.exp(-above / self.kT) * slot
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-30)
        sq_low = (weight * per_conf).sum(1).mean()

        topo = frame["topology", "atoms"]
        topo_mask = topo["mask"].to(pred.dtype)
        squared = sum(torch.log(topo[name] / topo[ref]).square() for name, ref in self.prior)
        prior = (squared * topo_mask).sum() / topo_mask.sum()

        loss = (
            self.energy_weight * sq_e / self.energy_scale**2
            + self.force_weight * sq_f / self.force_scale**2
            + self.low_energy_weight * sq_low / self.force_scale**2
            + self.prior_weight * prior
        )
        f_abs = (f_err.abs().sum(-1) * atom_mask).sum(-1) / (3.0 * atoms_per_slot)
        metrics = {
            "energy_mae": ((e_err.abs().sum(1) / count).mean()).detach(),
            "energy_rmse": sq_e.sqrt().detach(),
            "force_mae": (((f_abs * slot).sum(1) / count).mean()).detach(),
            "force_rmse": sq_f.sqrt().detach(),
            "low_energy_force_rmse": sq_low.sqrt().detach(),
            "prior": prior.detach(),
        }
        return loss, metrics
