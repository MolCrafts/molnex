"""Thole-damped induced-dipole polarization, solved exactly per graph.

Each atom carries an isotropic polarizability ``αᵢ`` (Å³). Its induced dipole
answers the field of the permanent charges and of every other induced dipole:

    μᵢ = αᵢ (Eᵢ + Σⱼ Tᵢⱼ μⱼ)   ⇔   (α⁻¹ − T) μ = E,

    Eᵢ  = Σⱼ sᵢⱼ λ₃(uᵢⱼ) qⱼ rᵢⱼ / rᵢⱼ³,
    Tᵢⱼ = [3 λ₅(uᵢⱼ) rᵢⱼ rᵢⱼᵀ − λ₃(uᵢⱼ) rᵢⱼ² I] / rᵢⱼ⁵        (i ≠ j),

with ``rᵢⱼ = rᵢ − rⱼ`` and the Thole exponential damping of the AMOEBA family,

    λ₃ = 1 − e^{−a u³},   λ₅ = 1 − (1 + a u³) e^{−a u³},   u³ = rᵢⱼ³ / √(αᵢ αⱼ).

The energy is ``U = −½ k Σᵢ μᵢ · Eᵢ`` (``k`` the Coulomb constant), which is the
stationary value of ``½ μᵀ(α⁻¹ − T)μ − μᵀE``: forces need no derivative of μ.

The permanent field is weighted by the special-bonds weights ``sᵢⱼ`` of the
pair list (1-2 and 1-3 excluded, 1-4 scaled, the rest whole), while the
dipole–dipole coupling acts between every two atoms of a graph, damped.

Solver: the ``3A × 3A`` system of every graph is assembled densely and solved
directly (``torch.linalg.solve``), as byteff2 does in training. It is exact,
has static shapes (graph-dense rows, padding masked) and is differentiable to
any order, so a force loss trains through it. It suits molecules and small
clusters, not a periodic liquid, for which an iterative solver is the remaining
work.

Deviations from byteff2 v1.1.1 (``PolarizationSolver``): the self term
``i = j`` is excluded (byteff2 clamps ``r`` to 1e-3 Å on the diagonal, which
adds ``a/αᵢ`` to ``α⁻¹``); the damping polarizabilities are the atoms' own
``α`` (byteff2 can pass a separately clipped copy).

References:
    Thole, B. T. Chem. Phys. 59, 341 (1981).
    Ren, P. & Ponder, J. W. J. Phys. Chem. B 107, 5933 (2003).
    Zheng, T. et al. arXiv:2508.08575 (2025), ByteFF-Pol.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from molpot.potentials.elec.prefactors import kcalmol_A
from molpot.potentials.potential import PairPotential
from molpot.potentials.registry import register

__all__ = ["Polarization"]


@register
class Polarization(PairPotential):
    """``pair induced/thole``: the induced-dipole energy of each graph.

    The batch must be graph-dense: ``N = B·A`` atom rows, graph ``g`` owning rows
    ``g·A … g·A + A − 1`` (the :class:`~molix.data.conformer_store.ConformerStore`
    layout), with ``atoms.mask`` marking the live atoms. Pairs give only the
    permanent-field weights; the coupling is dense.

    Args:
        special: ``(w12, w13, w14)`` weights of the permanent field (byteff2:
            ``(0, 0, 0.5)``).
        thole: Initial Thole damping ``a`` (AMOEBA 0.39); learnable as ``log a``.
        coulomb: Coulomb constant, energy·Å/e² (default kcal/mol).
        dtype: Dtype of the ``log a`` parameter.
    """

    style = "pair:induced/thole"
    params = ("charge", "alpha")

    def __init__(
        self,
        *,
        special: Sequence[float] = (0.0, 0.0, 0.5),
        thole: float = 0.39,
        coulomb: float = kcalmol_A,
        dtype: torch.dtype = torch.float32,
        wrt: Sequence[str] = (),
    ) -> None:
        super().__init__(cutoff=math.inf, special=special, wrt=wrt)
        if thole <= 0:
            raise ValueError(f"pair:induced/thole: thole must be positive, got {thole}")
        self.coulomb = float(coulomb)
        self.log_thole = nn.Parameter(torch.tensor(float(thole), dtype=dtype).log())

    def solve(
        self, frame: TensorDictBase, *, charge: torch.Tensor, alpha: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Induced dipoles and permanent field at every atom.

        Args:
            frame: A graph-dense batch with ``atoms.pos``, ``atoms.mask`` and the
                pair list.
            charge: ``(N,)`` e.
            alpha: ``(N,)`` Å³, positive on live atoms.

        Returns:
            ``(mu, field)``, each ``(N, 3)``: e·Å and e/Å² (no ``k``); zero on dead atoms.
        """
        pos = cast(torch.Tensor, frame["atoms", "pos"])
        dtype = pos.dtype
        n_graphs = int(frame["graphs"].batch_size[0])
        n_atoms = pos.shape[0]
        A = n_atoms // n_graphs
        live = cast(torch.Tensor, frame["atoms", "mask"]).reshape(n_graphs, A).to(dtype)
        live_pair = (
            live[:, :, None]
            * live[:, None, :]
            * (1.0 - torch.eye(A, dtype=dtype, device=pos.device))
        )

        # Permanent-field weights s_ij, symmetric, from the listed pairs.
        pair_index, _, weight = self.geometry(frame)
        i, j = pair_index[:, 0], pair_index[:, 1]
        g = i // A
        base = g * (A * A)
        li, lj = i - g * A, j - g * A
        scale = (
            weight.new_zeros(n_graphs * A * A)
            .index_add(0, base + li * A + lj, weight)
            .index_add(0, base + lj * A + li, weight)
            .reshape(n_graphs, A, A)
        )

        x = pos.reshape(n_graphs, A, 3)
        diff = x[:, :, None, :] - x[:, None, :, :]  # r_i − r_j, (G, A, A, 3)
        r2 = torch.where(live_pair > 0, (diff * diff).sum(-1), torch.ones_like(live_pair))
        r = r2.sqrt()
        a = alpha.to(dtype).reshape(n_graphs, A)
        a = torch.where(live > 0, a, torch.ones_like(a))
        u3 = r2 * r / (a[:, :, None] * a[:, None, :]).sqrt()
        decay = torch.exp(-self.log_thole.exp().to(dtype) * u3)
        lam3 = (1.0 - decay) * live_pair
        lam5 = (1.0 - (1.0 + self.log_thole.exp().to(dtype) * u3) * decay) * live_pair

        q = charge.to(dtype).reshape(n_graphs, A) * live
        inv_r3 = 1.0 / (r2 * r)
        field = ((scale * lam3 * inv_r3 * q[:, None, :])[..., None] * diff).sum(2)  # (G, A, 3)

        eye3 = torch.eye(3, dtype=dtype, device=pos.device)
        outer = diff[..., :, None] * diff[..., None, :]  # (G, A, A, 3, 3)
        inv_r5 = inv_r3 / r2
        coupling = (3.0 * lam5 * inv_r5)[..., None, None] * outer - (lam3 * inv_r3)[
            ..., None, None
        ] * eye3
        matrix = -coupling.permute(0, 1, 3, 2, 4).reshape(n_graphs, 3 * A, 3 * A)
        diagonal = (1.0 / a).repeat_interleave(3, dim=1)
        matrix = matrix + torch.diag_embed(diagonal)
        mu = torch.linalg.solve(matrix, field.reshape(n_graphs, 3 * A, 1))
        return mu.reshape(n_atoms, 3), field.reshape(n_atoms, 3)

    def atom_energy(self, frame: TensorDictBase, **params: torch.Tensor) -> torch.Tensor:
        """Per-atom energy ``(N,)``: ``−½ k μᵢ · Eᵢ``.

        Args:
            frame: The batch (see :meth:`solve`).
            **params: ``charge`` and ``alpha`` per atom; else ``atoms.charge`` /
                ``atoms.alpha``.
        """
        if params:
            charge, alpha = params["charge"], params["alpha"]
        else:
            charge = cast(torch.Tensor, frame["atoms", "charge"])
            alpha = cast(torch.Tensor, frame["atoms", "alpha"])
        mu, field = self.solve(frame, charge=charge, alpha=alpha)
        return -0.5 * self.coulomb * (mu * field).sum(-1)

    def graph_energy(self, frame: TensorDictBase, **params: torch.Tensor) -> torch.Tensor:
        """Energy per graph ``(B,)``: the atom energies summed over each graph."""
        per_atom = self.atom_energy(frame, **params)
        return per_atom.reshape(int(frame["graphs"].batch_size[0]), -1).sum(-1)

    def pair_energy(
        self, frame: TensorDictBase, **params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Not pairwise: the induced dipoles couple every atom of a graph."""
        raise TypeError("pair:induced/thole is many-body; use atom_energy or graph_energy")
