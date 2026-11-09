"""A training-shaped backward through the assembled container.

Every force comes from ``molix.autograd.Derivative`` (the closed-form
``energy_forces`` second path was removed on 2026-10-30); the case pinned here
is ``loss = E + mean(F²)`` back-propagating once over frozen nonbonded terms.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from molix.schema import ENERGY_KEY, FORCES_KEY
from molpot.forcefield import ForceField
from tests.conftest import place_edges
from tests.test_molpot.test_forcefield.conftest import with_graphs

DTYPE = torch.float64
_TOL = 1e-8

#: Cutoff (Å) of the ``lj/cut`` and open ``pair:coulomb`` styles declared
#: below, and the build radius of every placed ``pairs`` namespace here. Past
#: the largest intramolecular separation of any nonbonded fixture in this file
#: (0.95 Å for the four-atom chain, 1.9 Å for the triangle), so the list holds
#: every pair the deleted molpot enumerator produced (``composable-a0-03b``).
#: Bonded-only fixtures declare no pair style and carry no ``pairs``.
NONBONDED_CUTOFF = 10.0


def _autograd_forces(pot: torch.nn.Module, pos: torch.Tensor, **kwargs) -> torch.Tensor:
    leaf = pos.clone().requires_grad_(True)
    energy = pot(pos=leaf, **kwargs)
    (grad,) = torch.autograd.grad(energy, leaf)
    return -grad


def _bonded_batch() -> TensorDict:
    """A four-atom chain carrying every bonded term (one molecule)."""
    pos = torch.tensor(
        [[0.7, 0.1, 0.0], [0.0, 0.0, 0.0], [0.2, 0.8, 0.1], [1.0, 0.9, 0.4]], dtype=DTYPE
    )
    return with_graphs(
        TensorDict(
            {
                "atoms": TensorDict(
                    {"pos": pos, "batch": torch.zeros(4, dtype=torch.long)},
                    batch_size=[4],
                ),
                "bonds": TensorDict(
                    {
                        "atomi": torch.tensor([0, 1, 2], dtype=torch.long),
                        "atomj": torch.tensor([1, 2, 3], dtype=torch.long),
                    },
                    batch_size=[3],
                ),
                "angles": TensorDict(
                    {
                        "atomi": torch.tensor([0, 1], dtype=torch.long),
                        "atomj": torch.tensor([1, 2], dtype=torch.long),
                        "atomk": torch.tensor([2, 3], dtype=torch.long),
                    },
                    batch_size=[2],
                ),
                "propers": TensorDict(
                    {
                        "atomi": torch.tensor([0], dtype=torch.long),
                        "atomj": torch.tensor([1], dtype=torch.long),
                        "atomk": torch.tensor([2], dtype=torch.long),
                        "atoml": torch.tensor([3], dtype=torch.long),
                    },
                    batch_size=[1],
                ),
                "impropers": TensorDict(
                    {
                        "atomi": torch.tensor([1], dtype=torch.long),  # center
                        "atomj": torch.tensor([0], dtype=torch.long),
                        "atomk": torch.tensor([2], dtype=torch.long),
                        "atoml": torch.tensor([3], dtype=torch.long),
                    },
                    batch_size=[1],
                ),
            },
            batch_size=[],
        )
    )


def _full_batch() -> TensorDict:
    """Four-atom chain plus LJ/Coulomb atom params (nonbonded frozen), with ``pairs``."""
    batch = _bonded_batch()
    batch["atoms", "Z"] = torch.tensor([6, 1, 1, 1], dtype=torch.long)
    return place_edges(batch, cutoff=NONBONDED_CUTOFF)


def _full_potentials(*, charge: float = 0.0) -> ForceField:
    """Bonded (trainable) + nonbonded (frozen) ForceField."""
    return (
        ForceField(name="test", units="real")
        .def_bondstyle("harmonic")
        .def_anglestyle("harmonic")
        .def_dihedralstyle("periodic")
        .def_improperstyle("periodic")
        .def_pairstyle("lj/cut", cutoff=NONBONDED_CUTOFF)
        .def_pairstyle("coulomb", cutoff=NONBONDED_CUTOFF)
        .with_params(
            bonds={
                "k": torch.full((3,), 120.0, dtype=DTYPE, requires_grad=True),
                "r0": torch.full((3,), 1.09, dtype=DTYPE, requires_grad=True),
            },
            angles={
                "k": torch.full((2,), 80.0, dtype=DTYPE, requires_grad=True),
                "theta0": torch.full((2,), 1.91, dtype=DTYPE, requires_grad=True),
            },
            propers={
                "k": torch.tensor([[1.5, 0.8]], dtype=DTYPE, requires_grad=True),
                "periodicity": torch.tensor([1, 3], dtype=torch.long),
                "phase": torch.tensor([[0.3, 0.0]], dtype=DTYPE, requires_grad=True),
            },
            impropers={
                "k": torch.tensor([[1.2, 0.6]], dtype=DTYPE, requires_grad=True),
                "periodicity": torch.tensor([1, 2], dtype=torch.long),
                "phase": torch.tensor([[0.0, 0.0]], dtype=DTYPE, requires_grad=True),
            },
            atoms={
                "epsilon": torch.full((4,), 0.1, dtype=DTYPE),
                "sigma": torch.full((4,), 3.0, dtype=DTYPE),
                "charge": torch.full((4,), charge, dtype=DTYPE),
            },
        )
    )


class TestPotentialsTrainingBackward:
    def test_training_style_backward_full_forcefield(self) -> None:
        """``loss = E + mean(F²)`` back-propagates once with frozen nonbonded heads.

        Regresses the double-backward failure: computing nonbonded forces with
        ``create_graph=False`` freed the nonbonded energy graph, so a subsequent
        ``loss.backward()`` raised "backward through the graph a second time".
        """
        pots = _full_potentials().to_potentials(wrt=("atoms.pos",))
        out = pots(_full_batch())
        loss = out[ENERGY_KEY].sum() + out[FORCES_KEY].square().mean()
        loss.backward()
        assert pots.bond.k.grad is not None
        assert pots.bond.r0.grad is not None
        assert pots.angle.k.grad is not None
        assert pots.angle.theta0.grad is not None
        assert pots._charges().grad is None  # frozen
