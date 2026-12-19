"""Short-range intermolecular pair styles of a polarizable force field.

Three pieces into which ByteFF-Pol splits the non-electrostatic interaction, each
a :class:`~molpot.potentials.potential.PairPotential` over the cutoff pair list
with per-atom parameters combined by its own rule:

* :class:`PairRepExp` — exponential overlap repulsion with an ``r⁻¹²`` wall;
* :class:`PairDispDamped` — rationally damped ``C6`` dispersion;
* :class:`PairChargeTransfer` — attractive, short-ranged charge transfer.

Units are kcal/mol and Å like the rest of the Class-I path. The styles have no
molrs counterpart yet; the names follow the LAMMPS ``pair:<kind>/<form>`` pattern.

Reference:
    Zheng, T. et al. "Bridging Quantum Mechanics to Organic Liquid Properties via
    a Universal Force Field." arXiv:2508.08575 (2025), Methods (non-bonded terms);
    the forms below match the ``Exp6Pol`` layer of byteff2 v1.1.1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from molpot.potentials.potential import PairPotential
from molpot.potentials.registry import register
from molpot.potentials.vdw.lj126 import geometric_mean

__all__ = ["PairChargeTransfer", "PairDispDamped", "PairRepExp"]


class _PerAtomPair(PairPotential):
    """A pair style whose parameters are per-atom columns named by ``params``."""

    params: tuple[str, ...]

    def columns(
        self, frame: TensorDictBase, params: dict[str, torch.Tensor], dtype: torch.dtype
    ) -> list[torch.Tensor]:
        """The per-atom ``params`` columns: passed in, else the frame's ``atoms`` columns."""
        if params:
            return [params[name].to(dtype) for name in self.params]
        atoms = cast(TensorDictBase, frame["atoms"])
        missing = [name for name in self.params if name not in atoms.keys()]
        if missing:
            raise ValueError(
                f"{self.style}: no {missing} were passed and the frame has no such columns"
            )
        return [cast(torch.Tensor, atoms[name]).to(dtype) for name in self.params]


@register
class PairRepExp(_PerAtomPair):
    """``pair rep/exp``: ``w · [εᵢⱼ exp(λᵢⱼ (1 − r/r*ᵢⱼ)) + E_wall (s_rep/r)¹²]``.

    The exponential is the overlap repulsion; it saturates at ``r → 0``, so an
    ``r⁻¹²`` wall of fixed radius keeps atoms from passing through each other.
    ``εᵢⱼ = √(εᵢεⱼ)``, ``λᵢⱼ = √(λᵢλⱼ)``, ``r*ᵢⱼ = (r*ᵢ + r*ⱼ)/2`` (Lorentz–Berthelot).

    Deviation from byteff2: its exponential carries a factor 6 (``6ε exp(…)``),
    absorbed here into ``ε``.

    Args:
        cutoff: Radius, Å (``inf`` for none).
        special: ``(w12, w13, w14)`` weights.
        s_rep: Wall radius, Å: the separation at which the wall is ``E_wall``.
            A numerical guard, not a fitted coefficient (byteff2: 1.5 Å).
        wall_energy: ``E_wall``, kcal/mol.
    """

    style = "pair:rep/exp"
    params = ("eps_rep", "lam_rep", "r_star")

    def __init__(
        self,
        *,
        cutoff: float,
        special: Sequence[float],
        s_rep: float = 1.5,
        wall_energy: float = 1.0,
        wrt: Sequence[str] = (),
    ) -> None:
        super().__init__(cutoff=cutoff, special=special, wrt=wrt)
        self.s_rep = float(s_rep)
        self.wall_energy = float(wall_energy)

    def pair_energy(
        self, frame: TensorDictBase, **params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-pair energy from per-atom ``eps_rep``, ``lam_rep``, ``r_star``."""
        pair_index, r, weight = self.geometry(frame)
        eps, lam, r_star = self.columns(frame, params, r.dtype)
        i, j = pair_index[:, 0], pair_index[:, 1]
        eps_ij = geometric_mean(eps[i], eps[j])
        lam_ij = geometric_mean(lam[i], lam[j])
        r_star_ij = 0.5 * (r_star[i] + r_star[j])
        overlap = eps_ij * torch.exp(lam_ij * (1.0 - r / r_star_ij))
        wall = self.wall_energy * (self.s_rep / r).pow(12)
        return pair_index, weight * (overlap + wall)


@register
class PairDispDamped(_PerAtomPair):
    """``pair disp/damped``: ``−w · C6ᵢⱼ / (s_disp r*ᵢⱼ⁶ + r⁶)``.

    Exactly ``−C6/r⁶`` at long range; the constant in the denominator caps the
    well at short range. ``C6ᵢⱼ = √(C6ᵢ C6ⱼ)``, ``r*ᵢⱼ = (r*ᵢ + r*ⱼ)/2``.

    ``s_disp`` is a learnable coefficient (``log s_disp`` is the parameter):
    every physical coefficient is fitted, the literature value is its start.

    Args:
        cutoff: Radius, Å (``inf`` for none).
        special: ``(w12, w13, w14)`` weights.
        s_disp: Initial damping strength, dimensionless (byteff2: 120 with r*
            from the Tkatchenko–Scheffler free-atom radii).
        dtype: Dtype of the ``log s_disp`` parameter.
    """

    style = "pair:disp/damped"
    params = ("c6", "r_star")

    def __init__(
        self,
        *,
        cutoff: float,
        special: Sequence[float],
        s_disp: float = 120.0,
        dtype: torch.dtype = torch.float32,
        wrt: Sequence[str] = (),
    ) -> None:
        super().__init__(cutoff=cutoff, special=special, wrt=wrt)
        if s_disp <= 0:
            raise ValueError(f"pair:disp/damped: s_disp must be positive, got {s_disp}")
        self.log_s_disp = nn.Parameter(torch.tensor(float(s_disp), dtype=dtype).log())

    def pair_energy(
        self, frame: TensorDictBase, **params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-pair energy from per-atom ``c6`` (kcal mol⁻¹ Å⁶) and ``r_star`` (Å)."""
        pair_index, r, weight = self.geometry(frame)
        c6, r_star = self.columns(frame, params, r.dtype)
        i, j = pair_index[:, 0], pair_index[:, 1]
        c6_ij = geometric_mean(c6[i], c6[j])
        r_star_ij = 0.5 * (r_star[i] + r_star[j])
        s_disp = self.log_s_disp.exp().to(r.dtype)
        return pair_index, -weight * c6_ij / (s_disp * r_star_ij.pow(6) + r.pow(6))


@register
class PairChargeTransfer(_PerAtomPair):
    """``pair ct/exp3``: ``−w · εᵢⱼ r⁻⁴ exp[−(λᵢⱼ r / r*ᵢⱼ)³]``.

    Attractive and vanishing faster than any power of ``r``. ``εᵢⱼ = √(εᵢεⱼ)``
    (kcal mol⁻¹ Å⁴), ``λᵢⱼ = √(λᵢλⱼ)``, ``r*ᵢⱼ = (r*ᵢ + r*ⱼ)/2``.

    Deviation from byteff2: it prices intramolecular pairs from 1-6 on (it
    subtracts the 1-5 pairs); here intramolecular pairs from 1-5 on, the weights
    ``special`` covering 1-2 to 1-4 only.

    Args:
        cutoff: Radius, Å (``inf`` for none).
        special: ``(w12, w13, w14)`` weights.
    """

    style = "pair:ct/exp3"
    params = ("eps_ct", "lam_ct", "r_star")

    def pair_energy(
        self, frame: TensorDictBase, **params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-pair energy from per-atom ``eps_ct``, ``lam_ct``, ``r_star``."""
        pair_index, r, weight = self.geometry(frame)
        eps, lam, r_star = self.columns(frame, params, r.dtype)
        i, j = pair_index[:, 0], pair_index[:, 1]
        eps_ij = geometric_mean(eps[i], eps[j])
        lam_ij = geometric_mean(lam[i], lam[j])
        r_star_ij = 0.5 * (r_star[i] + r_star[j])
        return pair_index, -weight * eps_ij * r.pow(-4) * torch.exp(
            -(lam_ij * r / r_star_ij).pow(3)
        )
