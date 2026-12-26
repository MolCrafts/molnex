"""Fugue's parameter heads: the reference's symmetric pooling, bounded maps around references.

Each bonded head is the reference's (:class:`molpot.classical.SymmetricHead`
inside the :mod:`molpot.classical` term of the same style): the atom and bond
features of a term are read in every ordering that names it and pooled by a
sum. Fugue replaces the output transform. The reference maps a raw output to
``clamp(20 · tanh(raw) · std + mean)`` with a straight-through clamp; at that
gain one unit of ``raw`` moves a bond length by 3.8 Å, and a row driven past
the clamp keeps pulling on the features (the conditioning failure recorded for
Rondo). Fugue maps every parameter smoothly into a window around a physical
reference, with unit-order slope and saturating gradients, and zeroes the last
layer of every parameter MLP so the model starts on the references:

* bond ``r₀ = (r_cov,i + r_cov,j) · exp(bend(g · raw))`` in
  ``[0.78, 1.28] · (r_cov,i + r_cov,j)``, covalent radii from molpy's element
  table (Cordero 2008);
* bond, angle and improper ``K = K_ref · exp(bend(g · raw))`` in a ratio
  window (:class:`~molpot.classical.ExpAround`);
* angle ``θ₀ = lo + (hi − lo) · σ(g · raw + c)`` with ``c`` putting ``θ₀`` at
  the tetrahedral angle when ``raw = 0`` (:class:`LogisticInterval`);
* proper ``kₙ = k_max · tanh(raw / k_max)``, zero at ``raw = 0``
  (:class:`SymmetricBound`);
* charges: the reference's bond charge transfer with its bound set to
  ``charge_transfer_max`` and its last layer zeroed (zero charges at start);
* σ, ε: :class:`molpot.classical.LJHead` around the per-element UFF well.

The reference's hypervalent patch (constant parameters on P or S with five or
more bonds) is not applied: Fugue learns those terms like any other. Its
linear-centre rule (no torsion through a linear centre) and its rule that
only a C or N centre carries an improper are kept.

References:
    Zheng, T. et al. Chem. Sci. 2025, https://arxiv.org/abs/2408.12817
    (``model/ff_layers/mm_bonded.py``, ``mm_nonbonded.py``).
    Cordero, B. et al. "Covalent radii revisited." Dalton Trans. 2008, 2832.
    Rappé, A. K. et al. J. Am. Chem. Soc. 1992, 114, 10024 (UFF, Table 1).
"""

from __future__ import annotations

import math

import torch
from tensordict import TensorDictBase
from torch import nn

from molpot.classical import (
    AngleHarmonic,
    BondChargeCorrection,
    BondHarmonic,
    DihedralPeriodic,
    ExpAround,
    ImproperCvff,
)
from molrep.encoders.features import EncoderFeatures

from .spec import FugueHeadsSpec

__all__ = [
    "UFF_WELLS",
    "AngleHead",
    "BondHead",
    "ChargeHead",
    "ImproperHead",
    "LogisticInterval",
    "ProperHead",
    "SymmetricBound",
]

#: UFF ``(x_I Å, D_I kcal/mol)`` per atomic number (Rappé 1992, Table 1), the
#: Lennard-Jones prior centre: ``σ⁰ = x_I / 2^{1/6}``, ``ε⁰ = D_I``.
UFF_WELLS: dict[int, tuple[float, float]] = {
    1: (2.886, 0.044),
    5: (4.083, 0.180),
    6: (3.851, 0.105),
    7: (3.660, 0.069),
    8: (3.500, 0.060),
    9: (3.364, 0.050),
    14: (4.295, 0.402),
    15: (4.147, 0.305),
    16: (4.035, 0.274),
    17: (3.947, 0.227),
    35: (4.189, 0.251),
    53: (4.500, 0.339),
}


def _zero_output(mlp: nn.Sequential) -> None:
    """Zero the output linear of a :class:`~molrep.embedding.mlp.DenseMLP`: ``raw = 0`` at start."""
    last = mlp[-1]
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)


class LogisticInterval(nn.Module):
    """``lo + (hi − lo) · σ(gain · raw + c)``, ``c`` chosen so ``raw = 0`` gives *ref*.

    Args:
        lo: Lower asymptote.
        hi: Upper asymptote.
        ref: Value at ``raw = 0``, strictly inside ``(lo, hi)``.
        gain: ``raw`` scale.
    """

    def __init__(self, lo: float, hi: float, ref: float, *, gain: float) -> None:
        super().__init__()
        if not lo < ref < hi:
            raise ValueError(f"need lo < ref < hi, got {lo}, {ref}, {hi}")
        self.lo = float(lo)
        self.span = float(hi - lo)
        self.gain = float(gain)
        self.offset = math.log((ref - lo) / (hi - ref))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.lo + self.span * torch.sigmoid(self.gain * raw + self.offset)


class SymmetricBound(nn.Module):
    """``bound · tanh(raw / bound)``: slope one at zero, saturating at ``±bound``."""

    def __init__(self, bound: float) -> None:
        super().__init__()
        self.bound = float(bound)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.bound * torch.tanh(raw / self.bound)


def _head_settings(spec: FugueHeadsSpec, dtype: torch.dtype) -> dict[str, object]:
    return {
        "hidden_dim": spec.hidden,
        "width": spec.width,
        "layers": spec.layers,
        "out_hidden_dim": spec.out_hidden,
        "out_layers": spec.out_layers,
        # The reference window is replaced below; its gain is irrelevant.
        "tanh_output": 1.0,
        "dtype": dtype,
    }


def _ratio_window(spec: FugueHeadsSpec, bounds: tuple[float, float]) -> ExpAround:
    return ExpAround(spec.k_gain, lo=bounds[0], hi=bounds[1])


class BondHead(BondHarmonic):
    """``bond:harmonic`` ``K`` and ``r₀`` around ``K_ref`` and the covalent radii sum.

    Args:
        atom_dim: Atom feature width.
        bond_dim: Bond feature width.
        spec: Head settings.
        covalent_radius: ``(Z_max + 1,)`` Å, indexed by atomic number.
        dtype: Floating dtype of every parameter.
    """

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        spec: FugueHeadsSpec,
        *,
        covalent_radius: torch.Tensor,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(atom_dim, bond_dim, k_floor=1.0, **_head_settings(spec, dtype))
        self.windows = nn.ModuleDict(
            {
                "k": _ratio_window(spec, spec.k_bounds),
                "r0": ExpAround(
                    spec.bond_length_gain,
                    lo=spec.bond_length_bounds[0],
                    hi=spec.bond_length_bounds[1],
                ),
            }
        )
        self.k_ref = float(spec.bond_k_ref)
        self.register_buffer("covalent_radius", covalent_radius.to(dtype), persistent=False)
        for mlp in self.out.values():
            _zero_output(mlp)

    def predict(
        self, features: EncoderFeatures, frame: TensorDictBase, potential: nn.Module
    ) -> dict[str, torch.Tensor]:
        index = potential.index(frame).long()
        raw = self.raw(self.copies(features, frame, index))
        Z = frame["atoms", "Z"].long()
        r_ref = self.covalent_radius[Z[index[0]]] + self.covalent_radius[Z[index[1]]]
        k = self.windows["k"](raw["k"][:, 0], torch.full_like(r_ref, self.k_ref))
        return {"k": k, "r0": self.windows["r0"](raw["r0"][:, 0], r_ref)}


class AngleHead(AngleHarmonic):
    """``angle:harmonic`` ``K`` around ``K_ref`` and ``θ₀`` in a logistic interval."""

    def __init__(
        self, atom_dim: int, bond_dim: int, spec: FugueHeadsSpec, *, dtype: torch.dtype
    ) -> None:
        super().__init__(atom_dim, bond_dim, **_head_settings(spec, dtype))
        lo, hi = spec.theta_bounds
        self.windows = nn.ModuleDict(
            {
                "k": _ratio_window(spec, spec.k_bounds),
                "theta0": LogisticInterval(lo, hi, spec.theta_ref, gain=spec.theta_gain),
            }
        )
        self.k_ref = float(spec.angle_k_ref)
        for mlp in self.out.values():
            _zero_output(mlp)

    def predict(
        self, features: EncoderFeatures, frame: TensorDictBase, potential: nn.Module
    ) -> dict[str, torch.Tensor]:
        index = potential.index(frame).long()
        raw = self.raw(self.copies(features, frame, index))
        k_raw = raw["k"][:, 0]
        k = self.windows["k"](k_raw, torch.full_like(k_raw, self.k_ref))
        return {"k": k, "theta0": self.windows["theta0"](raw["theta0"][:, 0])}


class ProperHead(DihedralPeriodic):
    """``dihedral:periodic`` ``k₁…k₄`` bounded by ``±torsion_k_max``; 0 through a linear centre."""

    def __init__(
        self, atom_dim: int, bond_dim: int, spec: FugueHeadsSpec, *, dtype: torch.dtype
    ) -> None:
        super().__init__(atom_dim, bond_dim, **_head_settings(spec, dtype))
        self.windows = nn.ModuleDict({"k": SymmetricBound(spec.torsion_k_max)})
        for mlp in self.out.values():
            _zero_output(mlp)

    def predict(
        self, features: EncoderFeatures, frame: TensorDictBase, potential: nn.Module
    ) -> dict[str, torch.Tensor]:
        index = potential.index(frame).long()
        raw = self.raw(self.copies(features, frame, index))
        k = self.windows["k"](raw["k"])
        keep = ~frame["propers", "linear"].bool()
        return {"k": k * keep.unsqueeze(-1).to(k.dtype)}


class ImproperHead(ImproperCvff):
    """``improper:cvff`` ``K`` around ``K_ref``; only a C or N centre carries it."""

    def __init__(
        self, atom_dim: int, bond_dim: int, spec: FugueHeadsSpec, *, dtype: torch.dtype
    ) -> None:
        super().__init__(atom_dim, bond_dim, **_head_settings(spec, dtype))
        self.windows = nn.ModuleDict({"k": _ratio_window(spec, spec.improper_k_bounds)})
        self.k_ref = float(spec.improper_k_ref)
        for mlp in self.out.values():
            _zero_output(mlp)

    def predict(
        self, features: EncoderFeatures, frame: TensorDictBase, potential: nn.Module
    ) -> dict[str, torch.Tensor]:
        index = potential.index(frame).long()
        raw = self.raw(self.copies(features, frame, index))["k"][:, 0]
        k = self.windows["k"](raw, torch.full_like(raw, self.k_ref))
        centre_z = frame["atoms", "Z"][index[0]]
        keep = (centre_z == 6) | (centre_z == 7)
        return {"k": k * keep.to(k.dtype)}


class ChargeHead(BondChargeCorrection):
    """Bond charge transfer bounded by ``charge_transfer_max``, starting near zero transfer.

    **Not at zero.** The other heads zero their output layer and start at their
    references, but zero transfer is a stationary point of every energy the
    charges enter: the Coulomb energy is quadratic in ``q``, so ``∂E/∂q = 0``
    at ``q = 0`` and a zeroed output layer receives no gradient from energies
    or forces at all. Until 2026-12-26 it was zeroed, and every Fugue trained
    on energies and forces alone kept ``q ≡ 0`` (no electrostatics; only a
    term linear in ``q`` — a dipole or charge anchor — ever moved it). The
    output layer now keeps PyTorch's initialisation scaled by 0.1: charges of
    order 10⁻² e, off the saddle, from which the Coulomb gradient grows.
    """

    def __init__(
        self, atom_dim: int, bond_dim: int, spec: FugueHeadsSpec, *, dtype: torch.dtype
    ) -> None:
        super().__init__(
            atom_dim,
            bond_dim,
            hidden_dim=spec.charge_hidden,
            width=spec.charge_width,
            layers=spec.charge_layers,
            out_hidden_dim=spec.charge_out_hidden,
            out_layers=spec.charge_out_layers,
            tanh_output=spec.charge_transfer_max,
            dtype=dtype,
        )
        # The transfer reads pre(i→j) − pre(j→i): the output bias of ``pre``
        # cancels exactly and would be a parameter without a gradient.
        self.pre[-1].register_parameter("bias", None)
        with torch.no_grad():
            self.out[-1].weight.mul_(0.1)
            if self.out[-1].bias is not None:
                self.out[-1].bias.zero_()
