"""A Class-I field moved between non-bonded conventions, with what the move loses.

Two force fields of one functional form still disagree when they are read
under different conventions: AMBER / GAFF mix σ arithmetically and weight 1-4
Coulomb by 1/1.2, OPLS-AA mixes geometrically and weights it by ½. Neither
difference is a change of basis, so neither move is exact:

* :class:`MixingFit` refits the atoms' σ so that the target rule gives, over
  every pair of them, the pair σ the source rule gave;
* :class:`OneFourFold` moves the 1-4 pair energy by which the source differs
  from the target into the target's bonded parameters, to first order: the
  cosine coefficients of the difference along each dihedral into its series,
  the dihedral-averaged gradient into the equilibrium values of the bonds and
  angles on the path.

Both return the residual beside the parameters; neither decides what residual
is acceptable. Both are host-side, once per molecule — not a hot path.

Measured on ByteFF-26 → OPLS-AA conventions (spec
``general-ff-01-profile-projection``): 128 torsion scans, energy RMSE against
the source 0.159 kcal/mol after the fold, 0.954 against 0.962 kcal/mol against
QM for the source itself.

References:
    Jorgensen, W. L., Maxwell, D. S. & Tirado-Rives, J. J. Am. Chem. Soc. 118,
    11225 (1996). https://doi.org/10.1021/ja9621760  (OPLS-AA: geometric σ, 1-4 × ½)
    Cornell, W. D. et al. J. Am. Chem. Soc. 117, 5179 (1995).
    https://doi.org/10.1021/ja00124a002  (AMBER: arithmetic σ, 1-4 Coulomb × 1/1.2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from tensordict import TensorDictBase

__all__ = ["MixResidual", "MixingFit", "OneFourFold", "OneFourResidual", "PairConvention"]

#: Dihedral angles over which a 1-4 difference is read.
_PHI_POINTS = 72
#: Highest order of the difference a torsion series takes.
_ORDERS = 4


@dataclass(frozen=True)
class PairConvention:
    """How a field reads its Lennard-Jones rows and weights its 1-4 pairs.

    Args:
        mixing: ``"arithmetic"`` or ``"geometric"`` — the rule for the pair σ
            (ε is mixed geometrically by both).
        lj14: Weight of a 1-4 Lennard-Jones pair.
        coul14: Weight of a 1-4 Coulomb pair.
    """

    mixing: str
    lj14: float
    coul14: float

    def __post_init__(self) -> None:
        if self.mixing not in ("arithmetic", "geometric"):
            raise ValueError(f"mixing must be 'arithmetic' or 'geometric', got {self.mixing!r}")

    def pair_sigma(self, sigma_i: torch.Tensor, sigma_j: torch.Tensor) -> torch.Tensor:
        """The pair σ of two atoms' σ under this rule."""
        if self.mixing == "arithmetic":
            return 0.5 * (sigma_i + sigma_j)
        return (sigma_i * sigma_j).sqrt()

    def one_four(
        self,
        r: torch.Tensor,
        *,
        epsilon: torch.Tensor,
        sigma: torch.Tensor,
        charge_product: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Energy of a 1-4 pair and its derivative along the separation.

        ``E = w_lj 4ε[(σ/r)¹² − (σ/r)⁶] + w_coul k_e q_i q_j / r``.

        Args:
            r: Separations, Å.
            epsilon: Pair well depth, broadcastable to ``r``.
            sigma: Pair σ, broadcastable to ``r``.
            charge_product: ``k_e q_i q_j``, broadcastable to ``r``.

        Returns:
            ``(E, dE/dr)``, each of the shape of ``r``.
        """
        sr6 = (sigma / r) ** 6
        energy = self.lj14 * 4.0 * epsilon * (sr6 * sr6 - sr6) + self.coul14 * charge_product / r
        slope = (
            self.lj14 * 4.0 * epsilon * (6.0 * sr6 - 12.0 * sr6 * sr6) / r
            - self.coul14 * charge_product / r**2
        )
        return energy, slope


@dataclass(frozen=True)
class MixResidual:
    """What a σ refit loses: the relative error of the pair σ over unlike pairs, weighted ``εᵢεⱼ``.

    Args:
        rms_before: Weighted RMS relative error with σ left as it was.
        rms_after: Weighted RMS relative error after the fit.
        max_before: Largest relative error over pairs of non-zero weight, before.
        max_after: The same, after.
    """

    rms_before: float
    rms_after: float
    max_before: float
    max_after: float


class MixingFit:
    """The σ under which the target combining rule reproduces the source rule's pair σ.

    Weighted least squares over every pair of atoms, like pairs included
    (they hold each σ in place), a pair's weight ``εᵢεⱼ``. A pair with a row
    of its own (NBFIX) follows no rule and is left out. An atom with
    ``ε = 0`` keeps its σ. ε is untouched: both rules mix it alike. With a
    geometric target the unknown is ``ln σ`` (``ln σᵢ + ln σⱼ = 2 ln s``); with
    an arithmetic one it is σ, each equation divided by its target so that the
    residual is relative.

    Args:
        source: The convention the σ are written under.
        target: The convention they are to be read under.
    """

    def __init__(self, source: PairConvention, target: PairConvention) -> None:
        self.source = source
        self.target = target

    def _classes(
        self, epsilon: torch.Tensor, sigma: torch.Tensor, crossed: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Distinct ``(ε, σ)`` rows, each atom's class, and the class pairs with their weights."""
        if epsilon.shape != sigma.shape or epsilon.dim() != 1:
            raise ValueError(
                f"epsilon and sigma must both be (N,), got {tuple(epsilon.shape)} and "
                f"{tuple(sigma.shape)}"
            )
        if bool((sigma <= 0).any()) or bool((epsilon < 0).any()):
            raise ValueError("every sigma must be positive and every epsilon non-negative")
        n_atoms = epsilon.shape[0]
        # An atom with a cross row is a class of its own, so that the pairs
        # left out are left out for it alone.
        alone = torch.zeros(n_atoms, dtype=epsilon.dtype)
        if crossed is not None:
            if crossed.shape != (n_atoms, n_atoms) or not bool((crossed == crossed.T).all()):
                raise ValueError(f"crossed must be a symmetric ({n_atoms}, {n_atoms}) mask")
            has = crossed.any(dim=1)
            alone = torch.where(has, torch.arange(1, n_atoms + 1), 0).to(epsilon.dtype)
        keyed, inverse, counts = torch.unique(
            torch.stack([epsilon, sigma, alone], dim=1),
            dim=0,
            return_inverse=True,
            return_counts=True,
        )
        rows = keyed[:, :2]
        n = rows.shape[0]
        i, j = torch.triu_indices(n, n)
        count = counts.to(rows.dtype)
        pairs = torch.where(i == j, count[i] * (count[i] + 1.0) / 2.0, count[i] * count[j])
        weight = pairs * rows[i, 0] * rows[j, 0]
        if crossed is not None:
            member = torch.zeros(n, dtype=torch.long).index_put((inverse,), torch.arange(n_atoms))
            weight = torch.where(crossed[member[i], member[j]], torch.zeros_like(weight), weight)
        return rows, inverse, i, j, weight

    def fit(
        self, epsilon: torch.Tensor, sigma: torch.Tensor, *, crossed: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The refitted σ.

        Args:
            epsilon: Well depths ``(N,)``.
            sigma: σ under the source rule ``(N,)``, Å.
            crossed: ``(N, N)`` bool, symmetric: pairs priced by a row of
                their own. ``None`` when the field has none.

        Returns:
            σ under the target rule ``(N,)``.

        Raises:
            ValueError: A non-positive σ or a negative ε, or rows that admit no fit.
        """
        if self.source.mixing == self.target.mixing:
            return sigma.clone()
        rows, inverse, i, j, weight = self._classes(epsilon, sigma, crossed)
        free = rows[:, 0] > 0
        if not bool(free.any()):
            return sigma.clone()
        aim = self.source.pair_sigma(rows[i, 1], rows[j, 1])
        geometric = self.target.mixing == "geometric"
        scale = torch.ones_like(aim) if geometric else 1.0 / aim
        rhs = 2.0 * aim.log() if geometric else 2.0 * aim
        w = weight * scale * scale
        n = rows.shape[0]
        normal = torch.zeros(n, n, dtype=rows.dtype)
        for a, b in ((i, i), (j, j), (i, j), (j, i)):
            normal.index_put_((a, b), w, accumulate=True)
        moment = torch.zeros(n, dtype=rows.dtype)
        moment.index_put_((i,), w * rhs, accumulate=True)
        moment.index_put_((j,), w * rhs, accumulate=True)
        factor, info = torch.linalg.cholesky_ex(normal[free][:, free])
        if int(info) != 0:
            raise ValueError("the rows admit no sigma fit")
        solved = torch.cholesky_solve(moment[free][:, None], factor)[:, 0]
        fitted = rows[:, 1].clone()
        fitted[free] = solved.exp() if geometric else solved
        if not bool((torch.isfinite(fitted) & (fitted > 0)).all()):
            raise ValueError("the fit gives a non-positive sigma")
        return fitted[inverse]

    def residual(
        self,
        epsilon: torch.Tensor,
        sigma: torch.Tensor,
        fitted: torch.Tensor,
        *,
        crossed: torch.Tensor | None = None,
    ) -> MixResidual:
        """The pair-σ error of reading ``sigma`` and ``fitted`` under the target rule.

        Args:
            epsilon: ``(N,)``.
            sigma: σ under the source rule ``(N,)``.
            fitted: σ returned by :meth:`fit` ``(N,)``.
            crossed: As passed to :meth:`fit`.
        """
        rows, inverse, i, j, weight = self._classes(epsilon, sigma, crossed)
        # One fitted value per class: equal (ε, σ) rows share an unknown.
        new = torch.zeros(rows.shape[0], dtype=rows.dtype).index_put((inverse,), fitted)
        unlike = (i != j) & (weight > 0)
        if not bool(unlike.any()):
            return MixResidual(0.0, 0.0, 0.0, 0.0)
        i, j, weight = i[unlike], j[unlike], weight[unlike]
        aim = self.source.pair_sigma(rows[i, 1], rows[j, 1])
        before = self.target.pair_sigma(rows[i, 1], rows[j, 1]) / aim - 1.0
        after = self.target.pair_sigma(new[i], new[j]) / aim - 1.0
        total = weight.sum()
        return MixResidual(
            rms_before=float(((weight * before**2).sum() / total).sqrt()),
            rms_after=float(((weight * after**2).sum() / total).sqrt()),
            max_before=float(before.abs().max()),
            max_after=float(after.abs().max()),
        )


@dataclass(frozen=True)
class OneFourResidual:
    """What a 1-4 fold did and left.

    Args:
        folded: 1-4 pairs whose difference was folded.
        unfolded: 1-4 pairs no proper row ends on: nothing folded.
        unrepresented_rms: RMS over the folded rows and the dihedral of the
            part of the difference outside the series (orders above 4).
        bond_strain_rms: RMS over the folded rows and the dihedral of the
            gradient along each bond that its dihedral average does not hold —
            the strain a form without bond-torsion terms cannot take (energy
            per length).
        angle_strain_rms: The same for the angles (energy per radian).
    """

    folded: int
    unfolded: int
    unrepresented_rms: float
    bond_strain_rms: float
    angle_strain_rms: float


class OneFourFold:
    """The 1-4 energy by which a reference convention differs, moved into the bonded parameters.

    For each proper row ``i-j-k-l`` whose ends are a 1-4 pair, the difference
    ``D(φ) = E₁₄(reference) − E₁₄(own)`` of that pair is read at 72 dihedral
    angles on the geometry of the row's own ``r0`` and ``θ0``. Its cosine
    coefficients ``aₙ``, ``n = 1 … 4``, enter the row's series
    ``Σ kₙ (1 + cos(nφ − δₙ))``, ``δₙ = 0`` (odd ``n``) / ``180°`` (even), as
    ``kₙ += (−1)ⁿ⁺¹ aₙ``; its dihedral-averaged gradient ``g`` along each of
    the three bonds and two angles shifts their equilibrium value by
    ``−g / 2K`` (energies ``K (x − x₀)²``). A pair several proper rows end on
    is shared equally among them.

    Args:
        own: The convention the returned parameters are read under.
        reference: The convention whose 1-4 energy is to be reproduced.
        coulomb: The Coulomb constant in the caller's units.
    """

    def __init__(self, own: PairConvention, reference: PairConvention, *, coulomb: float) -> None:
        self.own = own
        self.reference = reference
        self.coulomb = float(coulomb)

    def fold(
        self,
        frame: TensorDictBase,
        *,
        epsilon: torch.Tensor,
        sigma: torch.Tensor,
        reference_sigma: torch.Tensor,
        charge: torch.Tensor,
        bond_k: torch.Tensor,
        bond_r0: torch.Tensor,
        angle_k: torch.Tensor,
        angle_theta0: torch.Tensor,
        torsion_k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, OneFourResidual]:
        """The moved bonded parameters.

        Args:
            frame: Batch with ``bonds.bond_index`` ``(2, Nb)``, ``angles`` and
                ``propers`` index columns, and ``pairs.pair_index`` /
                ``pairs.relation`` (3 = a 1-4 pair).
            epsilon: Well depths ``(N,)``.
            sigma: σ read under ``own`` ``(N,)``, Å.
            reference_sigma: σ read under ``reference`` ``(N,)``, Å.
            charge: Charges ``(N,)``, e.
            bond_k: ``(Nb,)``, energy / Å².
            bond_r0: ``(Nb,)``, Å.
            angle_k: ``(Na,)``, energy / rad².
            angle_theta0: ``(Na,)``, degrees.
            torsion_k: ``(Np, 4)`` or wider; column ``n − 1`` is ``kₙ``.

        Returns:
            ``(bond_r0, angle_theta0, torsion_k, residual)``.

        Raises:
            ValueError: A proper row whose bonds or angles are not rows of the
                frame, or a bond / angle with ``K ≤ 0`` that would have to move.
        """
        if torsion_k.shape[1] < _ORDERS:
            raise ValueError(f"torsion_k must have at least {_ORDERS} columns")
        bond_index = cast(torch.Tensor, frame["bonds", "bond_index"])
        bond_row = {(min(a, b), max(a, b)): row for row, (a, b) in enumerate(bond_index.T.tolist())}
        angles = torch.stack(
            [cast(torch.Tensor, frame["angles", c]) for c in ("atomi", "atomj", "atomk")], dim=1
        )
        angle_row = {
            (min(a, c), b, max(a, c)): row for row, (a, b, c) in enumerate(angles.tolist())
        }
        quads = torch.stack(
            [cast(torch.Tensor, frame["propers", c]) for c in ("atomi", "atomj", "atomk", "atoml")],
            dim=1,
        ).tolist()
        relation = cast(torch.Tensor, frame["pairs", "relation"])
        pair_index = cast(torch.Tensor, frame["pairs", "pair_index"])
        one_four = {(min(a, b), max(a, b)) for a, b in pair_index[relation == 3].tolist()}
        share: dict[tuple[int, int], int] = {}
        rows = []
        for row, (i, _, _, l) in enumerate(quads):
            ends = (min(i, l), max(i, l))
            if ends in one_four:
                share[ends] = share.get(ends, 0) + 1
                rows.append(row)
        empty = OneFourResidual(0, len(one_four), 0.0, 0.0, 0.0)
        if not rows:
            return bond_r0.clone(), angle_theta0.clone(), torsion_k.clone(), empty

        try:
            path_bonds = torch.tensor(
                [
                    [bond_row[min(a, b), max(a, b)] for a, b in ((i, j), (j, k), (k, l))]
                    for i, j, k, l in (quads[row] for row in rows)
                ]
            )
            path_angles = torch.tensor(
                [
                    [angle_row[min(a, c), b, max(a, c)] for a, b, c in ((i, j, k), (j, k, l))]
                    for i, j, k, l in (quads[row] for row in rows)
                ]
            )
        except KeyError as missing:
            raise ValueError(f"a proper row runs over {missing}, not a row of the frame") from None
        first = torch.tensor([quads[row][0] for row in rows])
        last = torch.tensor([quads[row][3] for row in rows])
        weight = torch.tensor(
            [1.0 / share[min(quads[row][0], quads[row][3]), max(quads[row][0], quads[row][3])]
             for row in rows],
            dtype=bond_r0.dtype,
        )  # fmt: skip

        r = bond_r0[path_bonds]  # (R, 3)
        theta = torch.deg2rad(angle_theta0[path_angles])  # (R, 2)
        phi = 2.0 * math.pi * torch.arange(_PHI_POINTS, dtype=r.dtype) / _PHI_POINTS
        s1, c1 = theta[:, :1].sin(), theta[:, :1].cos()
        s2, c2 = theta[:, 1:].sin(), theta[:, 1:].cos()
        sp, cp = phi.sin()[None, :], phi.cos()[None, :]
        r0, r1, r2 = r[:, :1], r[:, 1:2], r[:, 2:]
        # i = (r0 cos θ1, r0 sin θ1, 0), j = 0, k = (r1, 0, 0),
        # l = (r1 − r2 cos θ2, r2 sin θ2 cos φ, r2 sin θ2 sin φ): φ = 0 is cis.
        a = (r1 - r2 * c2 - r0 * c1).expand(-1, _PHI_POINTS)
        b = r2 * s2 * cp - r0 * s1
        c = r2 * s2 * sp
        separation = (a * a + b * b + c * c).sqrt()
        pair_epsilon = (epsilon[first] * epsilon[last]).sqrt()[:, None]
        product = (self.coulomb * charge[first] * charge[last])[:, None]
        e_ref, de_ref = self.reference.one_four(
            separation,
            epsilon=pair_epsilon,
            sigma=self.reference.pair_sigma(reference_sigma[first], reference_sigma[last])[:, None],
            charge_product=product,
        )
        e_own, de_own = self.own.one_four(
            separation,
            epsilon=pair_epsilon,
            sigma=self.own.pair_sigma(sigma[first], sigma[last])[:, None],
            charge_product=product,
        )
        difference = (e_ref - e_own) * weight[:, None]  # (R, P)
        pull = (de_ref - de_own) * weight[:, None] / separation
        gradient = torch.stack(
            [
                pull * (-c1 * a - s1 * b),
                pull * a,
                pull * (-c2 * a + s2 * cp * b + s2 * sp * c),
                pull * (r0 * s1 * a - r0 * c1 * b),
                pull * (r2 * s2 * a + r2 * c2 * cp * b + r2 * c2 * sp * c),
            ],
            dim=-1,
        )  # (R, P, 5): three bonds, two angles

        order = torch.arange(1, _ORDERS + 1, dtype=r.dtype)
        basis = (order[:, None] * phi[None, :]).cos()  # (4, P)
        coefficient = 2.0 * (difference[:, None, :] * basis[None]).mean(-1)  # (R, 4)
        series = difference.mean(-1, keepdim=True) + coefficient @ basis
        sign = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=r.dtype)
        moved_k = torch.zeros_like(torsion_k)
        moved_k[:, :_ORDERS] = moved_k[:, :_ORDERS].index_add(
            0, torch.tensor(rows), coefficient * sign
        )

        average = gradient.mean(1)  # (R, 5)
        spread = (gradient - average[:, None, :]).square().mean(1)
        bond_g = torch.zeros_like(bond_r0).index_add(
            0, path_bonds.reshape(-1), average[:, :3].reshape(-1)
        )
        angle_g = torch.zeros_like(angle_theta0).index_add(
            0, path_angles.reshape(-1), average[:, 3:].reshape(-1)
        )
        for name, g, k in (("bond", bond_g, bond_k), ("angle", angle_g, angle_k)):
            if bool(((g != 0) & ~(k > 0)).any()):
                raise ValueError(f"a {name} with K <= 0 cannot take a gradient")
        still = torch.zeros(())
        new_r0 = bond_r0 - torch.where(bond_g != 0, bond_g / (2.0 * bond_k), still.to(r.dtype))
        new_theta0 = angle_theta0 - torch.rad2deg(
            torch.where(angle_g != 0, angle_g / (2.0 * angle_k), still.to(r.dtype))
        )
        residual = OneFourResidual(
            folded=len(share),
            unfolded=len(one_four) - len(share),
            unrepresented_rms=float((difference - series).square().mean().sqrt()),
            bond_strain_rms=float(spread[:, :3].mean().sqrt()),
            angle_strain_rms=float(spread[:, 3:].mean().sqrt()),
        )
        return new_r0, new_theta0, torsion_k + moved_k, residual
