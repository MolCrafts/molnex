"""Fugue: a learnable Class-I force field, parameters once per molecule, priced at K conformers.

Spec: ``src/molzoo/specs/fugue.md``. A covalent-graph encoder reads each
molecule's bond graph once; bounded heads predict every bonded parameter, the
bond charge transfers and the Lennard-Jones well; molpot prices them at every
conformer of the batch. The batch layout (spec §2) is
:class:`molix.data.conformer_store.ConformerStore`'s: a ``topology`` namespace
with ``B·A`` atom rows, and conformer-level ``atoms`` / valence / ``pairs`` /
``graphs`` whose rows are the topology's, repeated for ``K`` conformer slots.

References:
    Zheng, T. et al. "Data-driven parametrization of molecular mechanics force
    fields for expansive chemical space coverage." Chem. Sci. 2025.
    https://arxiv.org/abs/2408.12817
    Wang, Y. et al. "End-to-end differentiable construction of molecular
    mechanics force fields." Chem. Sci. 2022. https://arxiv.org/abs/2010.01196
"""

from __future__ import annotations

from pathlib import Path

import torch
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential
from molix.schema import ENERGY_KEY
from molpot.classical import LJHead
from molpot.potentials.angle import AngleHarmonic
from molpot.potentials.bond import BondHarmonic
from molpot.potentials.dihedral import DihedralPeriodic
from molpot.potentials.elec.prefactors import kcalmol_A
from molpot.potentials.improper import ImproperCvff
from molpot.potentials.pair import LJCut, PairCoulCut
from molrep.encoders.covalent_graph import CovalentGraphEncoder

from .heads import UFF_WELLS, AngleHead, BondHead, ChargeHead, ImproperHead, ProperHead
from .spec import FugueSpec

__all__ = ["Fugue"]

#: Rows of the per-element tables, indexed by atomic number (0 unused).
_Z_ROWS = 87


class Fugue(Potential, CovalentGraphEncoder):
    """Learnable Class-I force field over molecules with K conformers each.

    Args:
        spec: Encoder and head settings (:class:`~molzoo.fugue.spec.FugueSpec`).
        dtype: Floating dtype of every parameter and buffer.

    ``forward(frame)`` writes ``graphs.energy`` ``(B·K,)`` and ``atoms.forces``
    ``(B·K·A, 3)``; :meth:`energy` also writes the predicted per-atom
    ``topology.atoms.{charge, sigma, epsilon, sigma_ref, epsilon_ref}``.

    Example::

        model = Fugue(FugueSpec(), dtype=torch.float32).cuda()
        batch = store.batch(molecules, generator)    # ConformerStore
        out = model(batch)
        out["graphs", "energy"], out["atoms", "forces"]
    """

    def __init__(self, spec: FugueSpec, *, dtype: torch.dtype) -> None:
        super().__init__(spec.encoder, dtype=dtype)
        import molpy

        self.fugue_spec = spec
        heads = spec.heads
        atom_dim, bond_dim = self.width, self.bond_width
        radius = torch.zeros(_Z_ROWS, dtype=torch.float64)
        sigma0 = torch.ones(_Z_ROWS, dtype=torch.float64)
        epsilon0 = torch.full((_Z_ROWS,), 0.1, dtype=torch.float64)
        for z in range(1, _Z_ROWS):
            radius[z] = float(molpy.Element.by_number(z).covalent)
        for z, (x, d) in UFF_WELLS.items():
            sigma0[z] = x / 2.0 ** (1.0 / 6.0)
            epsilon0[z] = d
        self.register_buffer("sigma0", sigma0.to(dtype), persistent=False)
        self.register_buffer("epsilon0", epsilon0.to(dtype), persistent=False)

        self.bond_head = BondHead(atom_dim, bond_dim, heads, covalent_radius=radius, dtype=dtype)
        self.angle_head = AngleHead(atom_dim, bond_dim, heads, dtype=dtype)
        self.proper_head = ProperHead(atom_dim, bond_dim, heads, dtype=dtype)
        self.improper_head = ImproperHead(atom_dim, bond_dim, heads, dtype=dtype)
        self.charge_head = ChargeHead(atom_dim, bond_dim, heads, dtype=dtype)
        self.lj_head = LJHead(
            atom_dim,
            heads.pair_hidden,
            sigma_gain=heads.lj_sigma_gain,
            epsilon_gain=heads.lj_epsilon_gain,
            dtype=dtype,
        )

        self.bond = BondHarmonic()
        self.angle = AngleHarmonic()
        self.proper = DihedralPeriodic()
        self.improper = ImproperCvff()
        # Isolated molecules: every listed pair is priced (cutoff ∞); 1-2 and 1-3
        # pairs are not listed, so their weights are never read.
        self.lj = LJCut(cutoff=float("inf"), special=(0.0, 0.0, spec.lj_14), mixing="arithmetic")
        self.coulomb = PairCoulCut(
            cutoff=float("inf"),
            special=(0.0, 0.0, spec.coulomb_14),
            coulomb=kcalmol_A,
            dielectric=1.0,
        )
        self._derivative = Derivative(self.energy, wrt=("atoms.pos",))

    @classmethod
    def load(cls, path: str | Path, *, dtype: torch.dtype) -> Fugue:
        """Build the model a Fugue checkpoint describes and load its weights.

        The checkpoint is a ``torch.save`` mapping with ``"spec"`` (the
        :class:`FugueSpec` as a dict) and ``"model"`` (the state dict); other
        keys (training step, metrics) are ignored.

        Args:
            path: The checkpoint file.
            dtype: Build precision; the weights are cast to it.

        Returns:
            The loaded model, on the CPU.

        Raises:
            pydantic.ValidationError: The stored spec does not validate.
            RuntimeError: A key or shape of the state dict does not match.
        """
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        model = cls(FugueSpec.model_validate(checkpoint["spec"]), dtype=dtype)
        model.load_state_dict(checkpoint["model"])
        return model

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``graphs.energy`` ``(B·K,)`` and the predicted per-atom parameters.

        Args:
            frame: A :class:`~molix.data.conformer_store.ConformerStore` batch.

        Returns:
            The same frame.
        """
        topology = frame["topology"]
        n_molecules = topology["graphs"].batch_size[0]
        n_conformers = frame["graphs"].batch_size[0] // n_molecules
        features = CovalentGraphEncoder.forward(self, topology)

        def spread(value: torch.Tensor) -> torch.Tensor:
            """``(B·M, …)`` per molecule → ``(B·K·M, …)`` per conformer slot."""
            rows = value.shape[0] // n_molecules
            shaped = value.reshape(n_molecules, 1, rows, *value.shape[1:])
            return shaped.expand(n_molecules, n_conformers, rows, *value.shape[1:]).reshape(
                n_molecules * n_conformers * rows, *value.shape[1:]
            )

        Z = topology["atoms", "Z"].long()
        lj = self.lj_head(features.atom, sigma_ref=self.sigma0[Z], epsilon_ref=self.epsilon0[Z])
        charge = self.charge_head.predict(features, topology, self.coulomb)["charge"]
        bond = self.bond_head.predict(features, topology, self.bond)
        angle = self.angle_head.predict(features, topology, self.angle)
        proper = self.proper_head.predict(features, topology, self.proper)
        improper = self.improper_head.predict(features, topology, self.improper)

        k_proper = spread(proper["k"])
        k_improper = spread(improper["k"])
        energy = (
            self.bond.graph_energy(frame, k=spread(bond["k"]), r0=spread(bond["r0"]))
            + self.angle.graph_energy(frame, k=spread(angle["k"]), theta0=spread(angle["theta0"]))
            + self.proper.graph_energy(
                frame,
                k=k_proper,
                periodicity=self.proper_head.periodicity.expand_as(k_proper),
                phase=self.proper_head.phase.expand_as(k_proper),
            )
            + self.improper.graph_energy(
                frame,
                k=k_improper,
                sign=self.improper_head.sign.expand_as(k_improper),
                periodicity=self.improper_head.periodicity.expand_as(k_improper),
            )
            + self.lj.graph_energy(frame, epsilon=spread(lj["epsilon"]), sigma=spread(lj["sigma"]))
            + self.coulomb.graph_energy(frame, charge=spread(charge))
        )
        frame[ENERGY_KEY] = energy
        atoms = topology["atoms"]
        atoms["charge"] = charge
        for name in ("sigma", "epsilon", "sigma_ref", "epsilon_ref"):
            atoms[name] = lj[name]
        return frame
