"""Validated configuration of :class:`~molzoo.fugue.potential.Fugue`.

Torch-free: imports only ``pydantic``. Spec: ``src/molzoo/specs/fugue.md``.

Reference:
    Zheng, T. et al. "Data-driven parametrization of molecular mechanics force
    fields for expansive chemical space coverage." Chem. Sci. 2025.
    https://arxiv.org/abs/2408.12817
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from molrep.encoders.covalent_graph.spec import CovalentGraphEncoderSpec

__all__ = ["FugueHeadsSpec", "FugueSpec"]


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


class FugueSpec(BaseModel):
    """Configuration of :class:`~molzoo.fugue.potential.Fugue`.

    Attributes:
        encoder: The covalent-graph encoder (a smaller one than the reference's
            256-wide default: the pre-trial trains on under a thousand graphs).
        heads: The parameter heads.
        lj_14: LJ weight of a 1-4 pair.
        coulomb_14: Coulomb weight of a 1-4 pair.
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
