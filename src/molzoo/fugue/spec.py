"""Validated configuration of :class:`~molzoo.fugue.potential.Fugue`.

Torch-free: imports only ``pydantic``. Spec: ``src/molzoo/specs/fugue.md``.

Reference:
    Zheng, T. et al. "Data-driven parametrization of molecular mechanics force
    fields for expansive chemical space coverage." Chem. Sci. 2025.
    https://arxiv.org/abs/2408.12817
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from molrep.encoders.covalent_graph.spec import CovalentGraphEncoderSpec

__all__ = ["FugueHeadsSpec", "FugueSpec", "FugueTerms"]


class FugueHeadsSpec(BaseModel):
    """The parameter heads and their output maps (spec §4).

    Attributes:
        hidden: Hidden width of each bonded head's ``pre`` and ``post`` MLPs.
        width: Output width of ``pre`` and ``post``.
        layers: Linears in ``pre`` and in ``post``.
        out_hidden: Hidden width of each bonded parameter MLP.
        out_layers: Linears in each bonded parameter MLP.
        pair_hidden: Hidden width of the σ and ε MLPs.
        charge_hidden: Hidden width of the bond-charge ``pre`` MLP.
        charge_width: Output width of ``pre``.
        charge_layers: Linears in ``pre``.
        charge_out_hidden: Hidden width of the bond-charge ``out`` MLP.
        charge_out_layers: Linears in ``out``.
        charge_transfer_max: Largest charge one bond moves, e.
        bond_k_ref: Bond ``K`` at ``raw = 0``, kcal mol⁻¹ Å⁻² (LAMMPS, no ½).
        angle_k_ref: Angle ``K`` at ``raw = 0``, kcal mol⁻¹ rad⁻².
        improper_k_ref: Improper ``K`` at ``raw = 0``, kcal mol⁻¹.
        k_bounds: Window of a bond or angle ``K`` as ratios to its reference.
        improper_k_bounds: Window of an improper ``K`` as ratios to its reference.
        k_gain: Log change of a force constant per unit of ``raw``.
        bond_length_bounds: Window of ``r₀`` as ratios to the covalent radii sum.
        bond_length_gain: Log change of ``r₀`` per unit of ``raw``.
        theta_bounds: ``(lo, hi)`` of ``θ₀``, degrees.
        theta_ref: ``θ₀`` at ``raw = 0``, degrees.
        theta_gain: ``raw`` scale inside the logistic map of ``θ₀``.
        torsion_k_max: Largest ``|kₙ|`` of a proper, kcal/mol.
        lj_sigma_gain: Log change of σ per unit of ``raw``.
        lj_epsilon_gain: Log change of ε per unit of ``raw``.
        polar_hidden: Hidden width of each polarizable-parameter MLP.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    hidden: int = Field(default=128, gt=0)
    width: int = Field(default=128, gt=0)
    layers: int = Field(default=2, ge=1)
    out_hidden: int = Field(default=64, gt=0)
    out_layers: int = Field(default=2, ge=1)
    pair_hidden: int = Field(default=64, gt=0)
    charge_hidden: int = Field(default=128, gt=0)
    charge_width: int = Field(default=128, gt=0)
    charge_layers: int = Field(default=2, ge=1)
    charge_out_hidden: int = Field(default=64, gt=0)
    charge_out_layers: int = Field(default=2, ge=1)
    charge_transfer_max: float = Field(default=1.0, gt=0.0)
    bond_k_ref: float = Field(default=350.0, gt=0.0)
    angle_k_ref: float = Field(default=60.0, gt=0.0)
    improper_k_ref: float = Field(default=1.1, gt=0.0)
    k_bounds: tuple[float, float] = (0.125, 8.0)
    improper_k_bounds: tuple[float, float] = (1.0 / 32.0, 16.0)
    k_gain: float = Field(default=0.5, gt=0.0)
    bond_length_bounds: tuple[float, float] = (0.78, 1.28)
    bond_length_gain: float = Field(default=0.05, gt=0.0)
    theta_bounds: tuple[float, float] = (50.0, 180.0)
    theta_ref: float = Field(default=109.47, gt=0.0)
    theta_gain: float = Field(default=0.3, gt=0.0)
    torsion_k_max: float = Field(default=6.0, gt=0.0)
    lj_sigma_gain: float = Field(default=0.1, gt=0.0)
    lj_epsilon_gain: float = Field(default=1.0, gt=0.0)
    polar_hidden: int = Field(default=64, gt=0)


class FugueTerms(BaseModel):
    """One set of energy terms the network prices (spec §4.5).

    Bonded terms and the permanent point charges are always on. ``vdw = "lj"``
    with nothing else is the ByteFF-26 form (coul-only); ``"exp6"`` prices
    exponential repulsion and damped dispersion instead, and only then can
    polarization and charge transfer be switched on (their α and r* come from
    the same volume head): all three on is the ByteFF-Pol form.

    Attributes:
        vdw: ``"lj"`` (12-6) or ``"exp6"`` (repulsion + damped C6 dispersion).
        polarization: Thole-damped induced dipoles.
        charge_transfer: Short-range charge transfer.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vdw: Literal["lj", "exp6"] = "lj"
    polarization: bool = False
    charge_transfer: bool = False

    @model_validator(mode="after")
    def _polar_terms_need_exp6(self) -> FugueTerms:
        if (self.polarization or self.charge_transfer) and self.vdw != "exp6":
            raise ValueError("polarization and charge transfer need vdw = 'exp6'")
        return self


class FugueSpec(BaseModel):
    """Configuration of :class:`~molzoo.fugue.potential.Fugue`.

    Attributes:
        encoder: The covalent-graph encoder (a smaller one than the reference's
            256-wide default: the pre-trial trains on under a thousand graphs).
        heads: The parameter heads.
        lj_14: LJ (or repulsion and dispersion) weight of a 1-4 pair.
        coulomb_14: Coulomb weight of a 1-4 pair.
        modes: The term sets one set of weights serves; a built model prices
            one of them. With more than one, the charge and non-bonded heads
            read a learned embedding of the set (spec §4.5).
        induction_14: Weight of a 1-4 pair in the permanent field that
            polarizes the atoms (byteff2: 0.5).
        s_rep: Radius of the repulsion's ``r⁻¹²`` wall, Å.
        s_disp: Initial dispersion damping strength.
        thole: Initial Thole damping.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    encoder: CovalentGraphEncoderSpec = CovalentGraphEncoderSpec(
        width=128,
        n_layers=4,
        heads=8,
        head_dim=16,
        node_mlp=(64, 128, 2),
        edge_mlp=(64, 128, 2),
        ffn=(128, 2),
    )
    heads: FugueHeadsSpec = FugueHeadsSpec()
    lj_14: float = Field(default=0.5, ge=0.0, le=1.0)
    coulomb_14: float = Field(default=1.0 / 1.2, ge=0.0, le=1.0)
    modes: tuple[FugueTerms, ...] = (FugueTerms(),)
    induction_14: float = Field(default=0.5, ge=0.0, le=1.0)
    s_rep: float = Field(default=1.5, gt=0.0)
    s_disp: float = Field(default=120.0, gt=0.0)
    thole: float = Field(default=0.39, gt=0.0)

    @model_validator(mode="after")
    def _modes_are_distinct(self) -> FugueSpec:
        if not self.modes:
            raise ValueError("modes must name at least one term set")
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("modes must be distinct")
        return self
