"""Electrostatics of the MBIS density model: nuclei, Slater shells, point dipoles and quadrupoles.

Each atom is a nucleus of charge ``Z``, valence shells of population ``N_s``
and inverse width ``k_s`` (negative charge, density ``N_s k_s³/(8π) e^{−k_s r}``),
a point dipole ``μ`` and a traceless point quadrupole ``Θ`` (Buckingham's
definition, potential ``Θ_ab R_a R_b / R⁵``). For a pair ``i, j`` at
``R = x_j − x_i``, ``r = |R|``, ``n = R / r``::

    E_ij = k_e · w_ij · [ Z_i Z_j / r
                          − Z_i Σ_{t∈j} N_t V(r; k_t) − Z_j Σ_{s∈i} N_s V(r; k_s)
                          + Σ_{s∈i, t∈j} N_s N_t U(r; k_s, k_t)
                          + Φ_i′ (μ_j·n) + ⅓ (nΘ_j n)(Φ_i″ − Φ_i′/r)
                          − Φ_j′ (μ_i·n) + ⅓ (nΘ_i n)(Φ_j″ − Φ_j′/r)
                          + [μ_i·μ_j − 3 (μ_i·n)(μ_j·n)] / r³
                          + [5 (μ_i·n)(nΘ_j n) − 2 μ_i·Θ_j·n] / r⁴
                          − [5 (μ_j·n)(nΘ_i n) − 2 μ_j·Θ_i·n] / r⁴
                          + [35 (nΘ_i n)(nΘ_j n) − 20 (Θ_i n)·(Θ_j n) + 2 Θ_i:Θ_j] / (3 r⁵) ]

with ``V`` / ``U`` the shell potential and the shell-shell energy of
:mod:`molpot.potentials.elec.slater` and ``Φ_a(r) = Z_a/r − Σ_{s∈a} N_s V(r; k_s)``
the potential of atom ``a``'s spherical part. The anisotropic moments are point
moments: they feel the other atom's smeared charge through ``Φ``, and each
other undamped.

This is the internal electrostatic form of spec ``general-ff-02-electrostatics``
(permanent part; induction is a separate potential). Far from an atom it is the
point multipole expansion with ``q = Z − Σ N_s``; at contact the shells add the
charge-penetration energy a point model lacks (against PBE0/def2-TZVPD the ESP
error at the van der Waals surface is a third of the point multipoles').

References:
    Verstraelen, T. et al. J. Chem. Theory Comput. 12, 3894 (2016).
    https://doi.org/10.1021/acs.jctc.6b00456  (MBIS shells)
    Stone, A. J. "The Theory of Intermolecular Forces", 2nd ed., OUP 2013,
    ch. 3 (Cartesian multipole interaction tensors; Buckingham quadrupole).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDictBase

from molpot.potentials.elec.slater import slater_overlap, slater_potential
from molpot.potentials.potential import PairPotential

__all__ = ["SlaterMultipole"]


class SlaterMultipole(PairPotential):
    """Permanent electrostatics of nuclei, Slater shells, dipoles and quadrupoles.

    Not a molrs style: molpy declares no such pair style, so the potential is
    constructed directly and takes every parameter at the call.

    Args:
        cutoff: Radius, Å.
        special: ``(w12, w13, w14)`` Coulomb weights.
        coulomb: The Coulomb constant ``k_e`` in the caller's units
            (``332.0637…`` for kcal/mol, Å, e).
    """

    style = "pair:slater/multipole"

    def __init__(
        self, *, cutoff: float, special: Sequence[float], coulomb: float, wrt: Sequence[str] = ()
    ) -> None:
        super().__init__(cutoff=cutoff, special=special, wrt=wrt)
        if coulomb <= 0:
            raise ValueError(f"{self.style}: coulomb must be positive, got {coulomb}")
        self.coulomb = float(coulomb)

    def pair_energy(
        self, frame: TensorDictBase, **params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-pair energy.

        Args:
            frame: Batch with ``atoms.pos`` and the ``pairs`` namespace.
            core: Nuclear charges ``(N,)``, e.
            shell_population: Shell populations ``(N, S)``, e (positive
                numbers of electrons); unused slots are ``0``.
            shell_inverse_width: Shell inverse widths ``(N, S)``, Å⁻¹; any
                positive number in an unused slot.
            dipole: Laboratory-frame dipoles ``(N, 3)``, e·Å.
            quadrupole: Laboratory-frame traceless quadrupoles ``(N, 3, 3)``, e·Å².

        Returns:
            ``(pair_index (E, 2), energy (E,))``.
        """
        pair_index, vectors, r, weight = self._geometry_with_vectors(frame)
        # In the no-cutoff case a discarded reverse row carries r=inf.
        # Mask before the exponential kernels: zero times NaN is still NaN.
        active = weight != 0
        r = torch.where(active, r, 1.0)
        n = torch.where(active[:, None], vectors, 0.0) / r[:, None]
        energy = self._interaction(pair_index, r, n, **params)
        return pair_index, self.coulomb * weight * energy

    @staticmethod
    def _interaction(
        pair_index: torch.Tensor,
        r: torch.Tensor,
        n: torch.Tensor,
        *,
        core: torch.Tensor,
        shell_population: torch.Tensor,
        shell_inverse_width: torch.Tensor,
        dipole: torch.Tensor,
        quadrupole: torch.Tensor,
    ) -> torch.Tensor:
        """Unweighted permanent interaction for the supplied distances and directions."""
        src, tgt = pair_index[:, 0], pair_index[:, 1]
        dtype = r.dtype
        z_i, z_j = core.to(dtype)[src], core.to(dtype)[tgt]
        pop_i, pop_j = shell_population.to(dtype)[src], shell_population.to(dtype)[tgt]
        k_i, k_j = shell_inverse_width.to(dtype)[src], shell_inverse_width.to(dtype)[tgt]
        mu_i, mu_j = dipole.to(dtype)[src], dipole.to(dtype)[tgt]
        th_i, th_j = quadrupole.to(dtype)[src], quadrupole.to(dtype)[tgt]

        # Spherical parts: Φ_a and its radial derivatives at the other atom.
        v_i, dv_i, d2v_i = slater_potential(r[:, None], k_i)
        v_j, dv_j, d2v_j = slater_potential(r[:, None], k_j)
        dphi_i = -z_i / r**2 - (pop_i * dv_i).sum(-1)
        dphi_j = -z_j / r**2 - (pop_j * dv_j).sum(-1)
        d2phi_i = 2.0 * z_i / r**3 - (pop_i * d2v_i).sum(-1)
        d2phi_j = 2.0 * z_j / r**3 - (pop_j * d2v_j).sum(-1)
        overlap = slater_overlap(r[:, None, None], k_i[:, :, None], k_j[:, None, :])
        spherical = (
            z_i * z_j / r
            - z_i * (pop_j * v_j).sum(-1)
            - z_j * (pop_i * v_i).sum(-1)
            + (pop_i[:, :, None] * pop_j[:, None, :] * overlap).sum((-1, -2))
        )

        mun_i, mun_j = (mu_i * n).sum(-1), (mu_j * n).sum(-1)
        thn_i = torch.einsum("eab,eb->ea", th_i, n)
        thn_j = torch.einsum("eab,eb->ea", th_j, n)
        s_i, s_j = (thn_i * n).sum(-1), (thn_j * n).sum(-1)
        in_spherical = (
            dphi_i * mun_j
            + s_j * (d2phi_i - dphi_i / r) / 3.0
            - dphi_j * mun_i
            + s_i * (d2phi_j - dphi_j / r) / 3.0
        )
        point = (
            ((mu_i * mu_j).sum(-1) - 3.0 * mun_i * mun_j) / r**3
            + (5.0 * mun_i * s_j - 2.0 * (mu_i * thn_j).sum(-1)) / r**4
            - (5.0 * mun_j * s_i - 2.0 * (mu_j * thn_i).sum(-1)) / r**4
            + (
                35.0 * s_i * s_j
                - 20.0 * (thn_i * thn_j).sum(-1)
                + 2.0 * (th_i * th_j).sum((-1, -2))
            )
            / (3.0 * r**5)
        )
        return spherical + in_spherical + point

    def potential_at(
        self,
        points: torch.Tensor,
        pos: torch.Tensor,
        *,
        core: torch.Tensor,
        shell_population: torch.Tensor,
        shell_inverse_width: torch.Tensor,
        dipole: torch.Tensor,
        quadrupole: torch.Tensor,
    ) -> torch.Tensor:
        """Electrostatic potential of one molecule's density at probe points.

        ``φ(p) = k_e Σ_a [Z_a/d − Σ_s N_s V(d; k_s) + μ_a·R/d³ + R·Θ_a·R/d⁵]``
        with ``R = p − x_a``, ``d = |R|``. Every atom contributes to every
        point: no cutoff, no special weights, no periodic images. Not a hot
        path — it is the target of a rank fit, not a step of MD.

        Args:
            points: Probe positions ``(P, 3)``, Å.
            pos: Atom positions ``(N, 3)``, Å.
            core: ``(N,)``.
            shell_population: ``(N, S)``.
            shell_inverse_width: ``(N, S)``.
            dipole: ``(N, 3)``.
            quadrupole: ``(N, 3, 3)``.

        Returns:
            Potential ``(P,)``, energy per unit charge.
        """
        vectors = points[:, None, :] - pos[None, :, :]
        d = vectors.norm(dim=-1)
        shells = (shell_population * slater_potential(d[:, :, None], shell_inverse_width)[0]).sum(
            -1
        )
        moments = (vectors * dipole).sum(-1) / d**3 + torch.einsum(
            "pna,nab,pnb->pn", vectors, quadrupole, vectors
        ) / d**5
        return self.coulomb * (core / d - shells + moments).sum(-1)
