"""The objective of a force field trained on dimer interaction energies.

Reads three model outputs over the same geometries — the dimer ``AB`` and its
two monomers ``A`` and ``B``, each a
:class:`~molix.data.conformer_store.ConformerStore` batch drawn with the same
molecules and conformer slots — and compares the interaction energy
``ΔE = E(AB) − E(A) − E(B)`` with the dimer's label ``graphs.energy_ref``.
Every intramolecular term cancels in ``ΔE`` (same coordinates, same
parameters), so the loss sees the intermolecular interaction only.

``L = L_ΔE + w_c Σ_c L_c`` with, over live conformer slots,

* ``L_ΔE`` — the weighted squared error of ``ΔE`` over ``energy_scale²``;
* ``L_c`` — the same for one energy component ``c``: the predicted
  ``Σ_t Δgraphs.energy_<t>`` over the terms ``t`` named for it against the
  label ``graphs.<c>_ref`` (e.g. a SAPT term), skipping slots whose label is
  NaN.

The weight ``w = exp(−max(ΔE_ref, 0) / repulsive_decay)`` reads labels only:
it keeps the strongly repulsive geometries of a dissociation scan (up to
100 kcal/mol in DES370K) from dominating the bound region.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from tensordict import TensorDictBase
from torch import nn

__all__ = ["InteractionObjective"]


class InteractionObjective(nn.Module):
    """Interaction-energy loss with optional per-component terms.

    Args:
        energy_scale: kcal/mol, the training split's interaction-energy RMS.
        repulsive_decay: kcal/mol, the decay of the weight above zero.
        components: Label name → the energy terms (``graphs.energy_<term>``)
            whose interaction parts sum to it.
        component_weight: ``w_c``.

    ``forward(dimer, first, second)`` returns ``(loss, metrics)``; ``metrics``
    are detached unweighted errors in kcal/mol: ``interaction_mae``,
    ``interaction_rmse`` and ``<component>_rmse``.
    """

    def __init__(
        self,
        *,
        energy_scale: float,
        repulsive_decay: float = 10.0,
        components: Mapping[str, Sequence[str]] | None = None,
        component_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.energy_scale = float(energy_scale)
        self.repulsive_decay = float(repulsive_decay)
        self.components = {k: tuple(v) for k, v in (components or {}).items()}
        self.component_weight = float(component_weight)

    def forward(
        self, dimer: TensorDictBase, first: TensorDictBase, second: TensorDictBase
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        graphs = dimer["graphs"]
        pred = graphs["energy"]
        slot = graphs["mask"].reshape(pred.shape).to(pred.dtype)
        ref = graphs["energy_ref"].reshape(pred.shape).to(pred.dtype)

        def interaction(key: str) -> torch.Tensor:
            return (dimer["graphs", key] - first["graphs", key] - second["graphs", key]).reshape(
                pred.shape
            )

        weight = torch.exp(-ref.clamp_min(0.0) / self.repulsive_decay) * slot
        total_weight = weight.sum().clamp_min(1e-30)
        count = slot.sum().clamp_min(1.0)
        err = interaction("energy") - ref
        loss = (weight * err.square()).sum() / total_weight / self.energy_scale**2
        metrics = {
            "interaction_mae": ((err.abs() * slot).sum() / count).detach(),
            "interaction_rmse": ((err.square() * slot).sum() / count).sqrt().detach(),
        }
        for name, terms in self.components.items():
            label = graphs[f"{name}_ref"].reshape(pred.shape).to(pred.dtype)
            known = torch.isfinite(label).to(pred.dtype) * slot
            target = torch.nan_to_num(label)
            predicted = sum(interaction(f"energy_{term}") for term in terms)
            c_err = (predicted - target) * known
            c_weight = weight * known
            loss = (
                loss
                + self.component_weight
                * ((c_weight * c_err.square()).sum() / c_weight.sum().clamp_min(1e-30))
                / self.energy_scale**2
            )
            metrics[f"{name}_rmse"] = (
                (c_err.square().sum() / known.sum().clamp_min(1.0)).sqrt().detach()
            )
        return loss, metrics
