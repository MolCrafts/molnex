"""Lowering the permanent rank: point charges, or charges and dipoles, fitted to a potential.

The internal electrostatic form (:class:`~molpot.potentials.elec.slater_multipole.SlaterMultipole`)
carries shells, dipoles and quadrupoles. A target force field that carries
less receives a *refit*, not a truncation: its charges (and dipoles) are chosen
so that the potential outside the molecule stays as close as the lower rank
allows. Keeping the MBIS charges and dropping the rest leaves 2.07 kcal/(mol·e)
of potential error against the internal form at 1.6 van der Waals radii; the
refit leaves 1.31 with the default restraint and 0.33 when dipoles are kept
(24 molecules, spec ``general-ff-02-electrostatics``).

The fit is the restrained electrostatic-potential fit with atoms of one
symmetry class tied and the total charge held::

    min_z  mean_p |A z − φ|²  +  λ k_e² mean_i |z_i − z⁰_i|²     subject to  Σ_a q_a = Q

``z`` the class charges (and the atoms' Cartesian dipoles), ``z⁰`` the values
the restraint pulls toward.

References:
    Bayly, C. I. et al. J. Phys. Chem. 97, 10269 (1993).
    https://doi.org/10.1021/j100142a004  (restrained ESP fit; the restraint
    here is a harmonic one toward given values, not RESP's hyperbola toward 0)
    Singh, U. C. & Kollman, P. A. J. Comput. Chem. 5, 129 (1984).
    https://doi.org/10.1002/jcc.540050204  (points on scaled van der Waals shells)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

__all__ = ["PointMultipoleFit", "VdwShells"]


class VdwShells:
    """Probe points on scaled van der Waals spheres, outside every other atom's sphere.

    Args:
        scales: Multiples of the van der Waals radius, one shell each.
        points: Points per atom per shell before the buried ones are removed
            (a Fibonacci lattice on the sphere).
    """

    def __init__(self, scales: Sequence[float], *, points: int = 80) -> None:
        if not scales or min(scales) <= 0:
            raise ValueError(f"scales must be positive, got {tuple(scales)}")
        if points < 1:
            raise ValueError(f"points must be at least 1, got {points}")
        self.scales = tuple(float(s) for s in scales)
        k = torch.arange(points, dtype=torch.float64) + 0.5
        polar = torch.acos(1.0 - 2.0 * k / points)
        azimuth = math.pi * (1.0 + 5.0**0.5) * k
        self.unit = torch.stack(
            [polar.sin() * azimuth.cos(), polar.sin() * azimuth.sin(), polar.cos()], dim=1
        )

    def points(self, pos: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        """The probe points of one molecule.

        Args:
            pos: Atom positions ``(N, 3)``, Å.
            radii: Van der Waals radii ``(N,)``, Å.

        Returns:
            Points ``(P, 3)``; ``P`` depends on the geometry.
        """
        kept = []
        for scale in self.scales:
            reach = scale * radii.to(pos.dtype)
            p = (pos[:, None, :] + reach[:, None, None] * self.unit.to(pos.dtype)).reshape(-1, 3)
            buried = ((p[:, None, :] - pos[None, :, :]).norm(dim=-1) < reach - 1e-9).any(dim=1)
            kept.append(p[~buried])
        return torch.cat(kept)


class PointMultipoleFit:
    """Point charges, or charges and dipoles, of one molecule fitted to a potential on points.

    Args:
        points: Probe positions ``(P, 3)``, Å.
        pos: Atom positions ``(N, 3)``, Å.
        classes: Symmetry class of each atom ``(N,)``, integers ``0 … C−1``;
            atoms of one class receive one charge.
        coulomb: The Coulomb constant in the units of the potential fitted.
        dipoles: Fit an atomic dipole on every atom as well. Dipoles are
            Cartesian and not tied: equivalent atoms' dipoles differ by the
            molecule's symmetry operation, which the fit finds by itself.
    """

    def __init__(
        self,
        points: torch.Tensor,
        pos: torch.Tensor,
        classes: torch.Tensor,
        *,
        coulomb: float,
        dipoles: bool,
    ) -> None:
        n = pos.shape[0]
        if classes.shape != (n,):
            raise ValueError(f"classes must be ({n},), got {tuple(classes.shape)}")
        count = int(classes.max()) + 1
        if set(classes.tolist()) != set(range(count)):
            raise ValueError("classes must be the integers 0 … C−1 with none unused")
        vectors = points[:, None, :] - pos[None, :, :]
        d = vectors.norm(dim=-1)
        self.tie = torch.zeros(n, count, dtype=pos.dtype)
        self.tie[torch.arange(n), classes] = 1.0
        self.dipoles = dipoles
        self.coulomb = float(coulomb)
        self.charge_design = coulomb / d
        self.dipole_design = coulomb * (vectors / d[:, :, None] ** 3).reshape(len(points), 3 * n)

    def potential(self, charge: torch.Tensor, dipole: torch.Tensor | None = None) -> torch.Tensor:
        """Potential ``(P,)`` of point charges ``(N,)`` and, if given, dipoles ``(N, 3)``."""
        out = self.charge_design @ charge
        if dipole is not None:
            out = out + self.dipole_design @ dipole.reshape(-1)
        return out

    def fit(
        self,
        target: torch.Tensor,
        *,
        charge: torch.Tensor,
        dipole: torch.Tensor | None = None,
        restraint: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The charges (and dipoles) whose potential is closest to ``target``.

        Args:
            target: Potential on the points ``(P,)``.
            charge: Charges the restraint pulls toward ``(N,)``; their sum is
                the total charge the fit holds, and atoms of one class are
                pulled toward the class mean.
            dipole: Dipoles the restraint pulls toward ``(N, 3)``; required
                exactly when the fit carries dipoles.
            restraint: Weight ``λ`` of the restraint, Å⁻² (it multiplies
                ``k_e²``, so it does not depend on the energy unit); ``0`` is
                the unrestrained fit, ``1e-3`` moves MBIS charges by 0.05 e.

        Returns:
            ``(charge (N,), dipole (N, 3) or None)``.
        """
        if (dipole is not None) != self.dipoles:
            raise ValueError("a prior dipole is passed exactly when the fit carries dipoles")
        if restraint < 0:
            raise ValueError(f"restraint must not be negative, got {restraint}")
        n, count = self.tie.shape
        size = self.tie.sum(0)
        design, prior, hold = self.charge_design @ self.tie, (self.tie.T @ charge) / size, size
        if dipole is not None:
            design = torch.cat([design, self.dipole_design], dim=1)
            prior = torch.cat([prior, dipole.reshape(-1)])
            hold = torch.cat([hold, hold.new_zeros(3 * n)])
        p, m = design.shape
        weight = restraint * self.coulomb**2
        normal = design.T @ design / p + weight * torch.eye(m, dtype=design.dtype) / m
        rhs = design.T @ target / p + weight * prior / m
        # Stationarity of the Lagrangian; least squares because an unrestrained
        # fit of buried atoms leaves the normal matrix rank-deficient.
        system = torch.cat(
            [
                torch.cat([normal, hold[:, None]], dim=1),
                torch.cat([hold, hold.new_zeros(1)])[None, :],
            ]
        )
        solved = torch.linalg.lstsq(
            system, torch.cat([rhs, charge.sum()[None]])[:, None], driver="gelsd"
        ).solution[:m, 0]
        fitted = self.tie @ solved[:count]
        return fitted, (solved[count:].reshape(n, 3) if dipole is not None else None)
