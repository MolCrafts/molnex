"""InteractionObjective: ΔE = E(AB) − E(A) − E(B) against the dimer label."""

from __future__ import annotations

import math

import torch
from tensordict import TensorDict

from molix.core.losses.interaction import InteractionObjective


def _frame(energy, **columns) -> TensorDict:
    energy = torch.tensor(energy, dtype=torch.float64).reshape(2, 2)
    graphs = {"energy": energy, "mask": torch.tensor([[True, True], [True, False]])}
    graphs.update(
        {k: torch.tensor(v, dtype=torch.float64).reshape(2, 2) for k, v in columns.items()}
    )
    return TensorDict({"graphs": TensorDict(graphs, batch_size=[2, 2])}, batch_size=[])


REF = [-2.0, 1.0, 30.0, 99.0]


class TestInteractionObjective:
    def test_zero_when_the_interaction_matches(self):
        dimer = _frame([5.0, 9.0, 40.0, 0.0], energy_ref=REF)
        first = _frame([4.0, 5.0, 6.0, 0.0])
        second = _frame([3.0, 3.0, 4.0, 0.0])
        loss, metrics = InteractionObjective(energy_scale=1.0)(dimer, first, second)
        assert float(loss) == 0.0 and float(metrics["interaction_rmse"]) == 0.0

    def test_repulsive_geometries_weigh_less_and_dead_slots_not_at_all(self):
        objective = InteractionObjective(energy_scale=1.0, repulsive_decay=10.0)
        zeros = _frame([0.0] * 4)
        # A unit error on the bound slot only, then on the 30 kcal/mol slot only.
        bound, _ = objective(_frame([-1.0, 1.0, 30.0, 0.0], energy_ref=REF), zeros, zeros)
        repulsive, _ = objective(_frame([-2.0, 1.0, 31.0, 0.0], energy_ref=REF), zeros, zeros)
        dead, _ = objective(_frame([-2.0, 1.0, 30.0, 50.0], energy_ref=REF), zeros, zeros)
        w = [1.0, math.exp(-0.1), math.exp(-3.0)]
        assert math.isclose(float(bound), w[0] / sum(w), rel_tol=1e-12)
        assert math.isclose(float(repulsive), w[2] / sum(w), rel_tol=1e-12)
        assert float(dead) == 0.0

    def test_a_component_sums_its_terms_and_skips_missing_labels(self):
        objective = InteractionObjective(
            energy_scale=1.0, components={"ind": ("polarization", "charge_transfer")}
        )
        nan = float("nan")
        dimer = _frame(
            REF,
            energy_ref=REF,
            ind_ref=[-1.0, nan, -0.5, 0.0],
            energy_polarization=[-0.7, 5.0, -0.4, 0.0],
            energy_charge_transfer=[-0.3, 5.0, -0.1, 0.0],
        )
        zeros = _frame([0.0] * 4, energy_polarization=[0.0] * 4, energy_charge_transfer=[0.0] * 4)
        loss, metrics = objective(dimer, zeros, zeros)
        assert float(loss) < 1e-24 and float(metrics["ind_rmse"]) < 1e-12
