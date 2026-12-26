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
from molpot.classical import LJHead, PolarizableHead
from molpot.potentials.angle import AngleHarmonic
from molpot.potentials.bond import BondHarmonic
from molpot.potentials.dihedral import DihedralPeriodic
from molpot.potentials.elec.prefactors import kcalmol_A
from molpot.potentials.improper import ImproperCvff
from molpot.potentials.nonbonded import PairChargeTransfer, PairDispDamped, PairRepExp
from molpot.potentials.pair import LJCut, PairCoulCut
from molpot.potentials.polarization import Polarization
from molrep.encoders.covalent_graph import CovalentGraphEncoder
from molrep.encoders.features import EncoderFeatures

from .heads import UFF_WELLS, AngleHead, BondHead, ChargeHead, ImproperHead, ProperHead
from .spec import FugueSpec

__all__ = ["Fugue"]

#: Rows of the per-element tables, indexed by atomic number (0 unused).
_Z_ROWS = 87


class Fugue(Potential, CovalentGraphEncoder):
    """Learnable Class-I force field over molecules with K conformers each.

    The network carries the heads and energy terms of every term set in
    ``spec.modes``; a built model prices one of them, ``spec.modes[terms]``
    (spec §4.5). Models built with ``share=`` hold the same modules, so one set
    of weights is trained and evaluated under several term sets, each a static
    graph of its own.

    Args:
        spec: Encoder and head settings (:class:`~molzoo.fugue.spec.FugueSpec`).
        dtype: Floating dtype of every parameter and buffer.
        terms: Index into ``spec.modes`` of the term set this model prices.
        share: A model of the same spec whose modules this one adopts.

    ``forward(frame)`` writes ``graphs.energy`` ``(B·K,)`` and ``atoms.forces``
    ``(B·K·A, 3)``; :meth:`energy` also writes the per-term graph energies
    ``graphs.energy_<term>`` of the non-bonded terms and the predicted
    per-atom parameters under ``topology.atoms`` (``charge`` and those of the
    priced van der Waals form).

    Example::

        model = Fugue(FugueSpec(), dtype=torch.float32).cuda()
        batch = store.batch(molecules, generator)    # ConformerStore
        out = model(batch)
        out["graphs", "energy"], out["atoms", "forces"]
    """

    def __init__(
        self,
        spec: FugueSpec,
        *,
        dtype: torch.dtype,
        terms: int = 0,
        share: Fugue | None = None,
    ) -> None:
        super().__init__(spec.encoder, dtype=dtype)
        import molpy

        if not 0 <= terms < len(spec.modes):
            raise ValueError(f"terms {terms} is not an index into the {len(spec.modes)} modes")
        if share is not None and share.fugue_spec != spec:
            raise ValueError("a shared model must have the same spec")
        self.fugue_spec = spec
        self.terms = terms
        mode = spec.modes[terms]
        # Construction-time choices, constant under tracing (AGENTS.md: no
        # branches in the hot loop).
        self.price_lj = mode.vdw == "lj"
        self.price_polarization = mode.polarization
        self.price_charge_transfer = mode.charge_transfer
        any_lj = any(m.vdw == "lj" for m in spec.modes)
        any_exp6 = any(m.vdw == "exp6" for m in spec.modes)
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
        if any_lj:
            self.lj_head = LJHead(
                atom_dim,
                heads.pair_hidden,
                sigma_gain=heads.lj_sigma_gain,
                epsilon_gain=heads.lj_epsilon_gain,
                dtype=dtype,
            )
        if any_exp6:
            self.polar_head = PolarizableHead(
                atom_dim, heads.polar_hidden, n_elements=_Z_ROWS, dtype=dtype
            )
        if len(spec.modes) > 1:
            # Zero at start: every mode begins from the same parameters.
            self.mode_embedding = torch.nn.Parameter(
                torch.zeros(len(spec.modes), atom_dim, dtype=dtype)
            )

        self.bond = BondHarmonic()
        self.angle = AngleHarmonic()
        self.proper = DihedralPeriodic()
        self.improper = ImproperCvff()
        # Isolated molecules: every listed pair is priced (cutoff ∞); 1-2 and 1-3
        # pairs are not listed, so their weights are never read.
        pair_14 = (0.0, 0.0, spec.lj_14)
        if any_lj:
            self.lj = LJCut(cutoff=float("inf"), special=pair_14, mixing="arithmetic")
        if any_exp6:
            self.repulsion = PairRepExp(cutoff=float("inf"), special=pair_14, s_rep=spec.s_rep)
            self.dispersion = PairDispDamped(
                cutoff=float("inf"), special=pair_14, s_disp=spec.s_disp, dtype=dtype
            )
        if any(m.charge_transfer for m in spec.modes):
            self.charge_transfer = PairChargeTransfer(cutoff=float("inf"), special=(0.0, 0.0, 0.0))
        if any(m.polarization for m in spec.modes):
            self.polarization = Polarization(
                special=(0.0, 0.0, spec.induction_14),
                thole=spec.thole,
                coulomb=kcalmol_A,
                dtype=dtype,
            )
        self.coulomb = PairCoulCut(
            cutoff=float("inf"),
            special=(0.0, 0.0, spec.coulomb_14),
            coulomb=kcalmol_A,
            dielectric=1.0,
        )
        if share is not None:
            for name, child in share.named_children():
                if name != "_derivative":
                    setattr(self, name, child)
            for name, parameter in share.named_parameters(recurse=False):
                setattr(self, name, parameter)
        self._derivative = Derivative(self.energy, wrt=("atoms.pos",))

    @classmethod
    def load(cls, path: str | Path, *, dtype: torch.dtype, terms: int = 0) -> Fugue:
        """Build the model a Fugue checkpoint describes and load its weights.

        The checkpoint is a ``torch.save`` mapping with ``"spec"`` (the
        :class:`FugueSpec` as a dict) and ``"model"`` (the state dict); other
        keys (training step, metrics) are ignored.

        Args:
            path: The checkpoint file.
            dtype: Build precision; the weights are cast to it.
            terms: Index into the stored spec's ``modes`` of the term set to price.

        Returns:
            The loaded model, on the CPU.

        Raises:
            pydantic.ValidationError: The stored spec does not validate.
            RuntimeError: A key or shape of the state dict does not match.
        """
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        model = cls(FugueSpec.model_validate(checkpoint["spec"]), dtype=dtype, terms=terms)
        model.load_state_dict(checkpoint["model"])
        return model

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``graphs.energy`` ``(B·K,)`` and every predicted parameter.

        Per-atom parameters go to ``topology.atoms`` (``charge`` and the
        non-bonded ones), per-term ones to ``topology.bonds`` (``k``, ``r0``),
        ``topology.angles`` (``k``, ``theta0`` in degrees), ``topology.propers``
        (``k``, ``periodicity``, ``phase`` in degrees, one column per cosine
        term) and ``topology.impropers`` (``k``, ``sign``, ``periodicity``), in
        the conventions of the molpot terms that price them.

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
        bond = self.bond_head.predict(features, topology, self.bond)
        angle = self.angle_head.predict(features, topology, self.angle)
        proper = self.proper_head.predict(features, topology, self.proper)
        improper = self.improper_head.predict(features, topology, self.improper)
        if len(self.fugue_spec.modes) > 1:
            features = EncoderFeatures(
                atom=features.atom + self.mode_embedding[self.terms], bond=features.bond
            )
        charge = self.charge_head.predict(features, topology, self.coulomb)["charge"]
        atom_params: dict[str, torch.Tensor] = {"charge": charge}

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
        )
        terms = {"coulomb": self.coulomb.graph_energy(frame, charge=spread(charge))}
        if self.price_lj:
            lj = self.lj_head(features.atom, sigma_ref=self.sigma0[Z], epsilon_ref=self.epsilon0[Z])
            atom_params.update(lj)
            terms["lj"] = self.lj.graph_energy(
                frame, epsilon=spread(lj["epsilon"]), sigma=spread(lj["sigma"])
            )
        else:
            polar = self.polar_head(features.atom, Z=Z)
            atom_params.update(polar)
            r_star = spread(polar["r_star"])
            terms["repulsion"] = self.repulsion.graph_energy(
                frame,
                eps_rep=spread(polar["eps_rep"]),
                lam_rep=spread(polar["lam_rep"]),
                r_star=r_star,
            )
            terms["dispersion"] = self.dispersion.graph_energy(
                frame, c6=spread(polar["c6"]), r_star=r_star
            )
        if self.price_polarization:
            terms["polarization"] = self.polarization.graph_energy(
                frame, charge=spread(charge), alpha=spread(atom_params["alpha"])
            )
        if self.price_charge_transfer:
            terms["charge_transfer"] = self.charge_transfer.graph_energy(
                frame,
                eps_ct=spread(atom_params["eps_ct"]),
                lam_ct=spread(atom_params["lam_ct"]),
                r_star=spread(atom_params["r_star"]),
            )
        graphs = frame["graphs"]
        for name, value in terms.items():
            energy = energy + value
            graphs[f"energy_{name}"] = value
        frame[ENERGY_KEY] = energy
        atoms = topology["atoms"]
        for name, value in atom_params.items():
            atoms[name] = value
        # Every bonded parameter beside its terms, in the units the terms price
        # them in: what an exporter reads (molzoo.fugue.export).
        topology["bonds", "k"], topology["bonds", "r0"] = bond["k"], bond["r0"]
        topology["angles", "k"], topology["angles", "theta0"] = angle["k"], angle["theta0"]
        topology["propers", "k"] = proper["k"]
        topology["propers", "periodicity"] = self.proper_head.periodicity.expand_as(proper["k"])
        topology["propers", "phase"] = self.proper_head.phase.expand_as(proper["k"])
        topology["impropers", "k"] = improper["k"]
        topology["impropers", "sign"] = self.improper_head.sign.expand_as(improper["k"])
        topology["impropers", "periodicity"] = self.improper_head.periodicity.expand_as(
            improper["k"]
        )
        return frame
