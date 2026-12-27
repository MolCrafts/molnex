"""The Presto interaction layer.

One layer maps the invariant scalar state ``h`` and the equivariant sender
state (``V`` vectors, ``T`` symmetric rank-2 tensors) to the next one
(``src/molzoo/specs/presto.md`` §3.4–§3.9):

1. sender scalars ``e = [a(h_j), V_j·u, uᵀ T_j u]`` and pair amplitudes
   ``g = amp(e) ⊙ rad(B)`` — the only per-pair work, of fixed width;
2. Cartesian moments ``Σ_j g u^{⊗l}``, ``l = 0..3``, expanded to ``K`` channels
   ``A⁰, A¹, A², A³`` (optionally plus the whole-tensor transfer of the
   sender's ``V``, ``T u``, ``T``, ``sym(V u)``);
3. invariants ``[A⁰, Gram(A¹), Gram(A²), A¹·(A² A¹), Gram(A³)]``,
   standardised with calibrated statistics, passed through ``asinh``, then
   bounded per atom (the vector is divided by ``sqrt(1 + its mean square)``)
   and rescaled by a learned gain;
4. a pre-LayerNorm residual MLP update of ``h``;
5. the next ``V, T``: scalar-gated mixes of ``A¹, A²`` with an invariant
   per-atom norm.

Tensors are stored on their unique Cartesian components: a symmetric rank-2
tensor as ``(xx, yy, zz, xy, xz, yz)``, a symmetric rank-3 tensor as
``(xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz)``; ``w6`` / ``w10`` are
the multiplicities that turn a sum over unique components into the full
Frobenius product. Plain PyTorch only: no spherical harmonics, no
equivariance kernel.

Hot-path discipline: every branch is a plain attribute frozen by
``__init__`` (``first``, ``last``, ``transfer``); the statistics are buffers
written by :meth:`PrestoLayer.calibrate`, an eager method that
:meth:`PrestoLayer.forward` never calls.

Reference:
    No publication. Original design; the reference implementation is the
    prototype pinned in ``src/molzoo/specs/presto.md`` §9 (class ``Layer``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from molix.F.scatter import scatter_sum_compile_safe

__all__ = ["PrestoLayer"]

#: 6 unique components ``(xx, yy, zz, xy, xz, yz)`` → the full 3×3, row-major.
_IDX33 = (0, 3, 4, 3, 1, 5, 4, 5, 2)
#: Frobenius weights of the 6 unique components.
_W6 = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)
#: Multiplicities of ``xxx yyy zzz xxy xxz xyy yyz xzz yzz xyz``.
_W10 = (1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 6.0)
#: Added to every calibrated moment scale.
_SCALE_EPS = 1e-6


class PrestoLayer(nn.Module):
    """One Presto interaction layer.

    Args:
        hidden: Width ``H`` of the scalar state.
        channels: On-atom channels ``K`` per moment order.
        pair_channels: Pair amplitudes ``p``.
        message_channels: Sender channels ``c``.
        n_basis: Radial functions ``n_b``.
        first: The first layer: no ``V, T`` input (and no transfer).
        last: The last layer: no ``V, T`` output.
        transfer: Whole-tensor transfer (ignored by the first layer).
        sd_floor: Floor added to the feature standard deviation at calibration.
        dtype: Floating dtype every parameter and buffer is built at.

    Attributes:
        n_features: Number of invariants ``n_f = K + 3·K(K+1)/2 + K²``.
        moment_scale: Calibrated RMS of ``A⁰..A³`` ``(4,)``; ones until calibrated.
        feature_mean: Calibrated mean of the invariants ``(n_f,)``; zeros until calibrated.
        feature_std: Calibrated std of the invariants ``(n_f,)``; ones until calibrated.
        invariant_gain: Learned gain ``g`` on the bounded invariants ``(n_f,)``; ones at
            construction.
    """

    def __init__(
        self,
        *,
        hidden: int,
        channels: int,
        pair_channels: int,
        message_channels: int,
        n_basis: int,
        first: bool,
        last: bool,
        transfer: bool,
        sd_floor: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        H, K, p, c = hidden, channels, pair_channels, message_channels
        self.channels = K
        self.message_channels = c
        self.first = first
        self.last = last
        self.transfer = transfer and not first
        self.sd_floor = sd_floor
        n_scalars = c if first else 3 * c

        self.norm_in = nn.LayerNorm(H, dtype=dtype)
        self.send = nn.Linear(H, c, dtype=dtype)
        self.amp = nn.Linear(n_scalars, p, dtype=dtype)
        self.rad = nn.Linear(n_basis, p, bias=False, dtype=dtype)
        self.gain = nn.Linear(H, p, dtype=dtype)
        self.expand0 = nn.Linear(p, K, dtype=dtype)
        self.expand1 = nn.Linear(p, K, bias=False, dtype=dtype)
        self.expand2 = nn.Linear(p, K, bias=False, dtype=dtype)
        self.expand3 = nn.Linear(p, K, bias=False, dtype=dtype)
        if self.transfer:
            self.transfer_amp = nn.Linear(n_scalars, 4 * c, dtype=dtype)
            self.transfer_rad = nn.Linear(n_basis, 4 * c, bias=False, dtype=dtype)
            self.transfer1 = nn.Linear(2 * c, K, bias=False, dtype=dtype)
            self.transfer2 = nn.Linear(2 * c, K, bias=False, dtype=dtype)

        iu = torch.triu_indices(K, K)
        self.n_features = K + 3 * iu.shape[1] + K * K
        self.update1 = nn.Linear(H + self.n_features, H, dtype=dtype)
        self.update2 = nn.Linear(H, H, dtype=dtype)
        self.invariant_gain = nn.Parameter(torch.ones(self.n_features, dtype=dtype))
        if not last:
            self.norm_out = nn.LayerNorm(H, dtype=dtype)
            self.gate1 = nn.Linear(H, c * K, dtype=dtype)
            self.gate2 = nn.Linear(H, c * K, dtype=dtype)

        self.register_buffer("moment_scale", torch.ones(4, dtype=dtype))
        self.register_buffer("feature_mean", torch.zeros(self.n_features, dtype=dtype))
        self.register_buffer("feature_std", torch.ones(self.n_features, dtype=dtype))
        self.register_buffer("iu", iu[0] * K + iu[1], persistent=False)
        self.register_buffer("idx33", torch.tensor(_IDX33), persistent=False)
        self.register_buffer("w6", torch.tensor(_W6, dtype=dtype), persistent=False)
        self.register_buffer("w10", torch.tensor(_W10, dtype=dtype), persistent=False)

    def moments(
        self,
        scalars: torch.Tensor,
        vectors: torch.Tensor | None,
        tensors: torch.Tensor | None,
        edge_index: torch.Tensor,
        basis: torch.Tensor,
        unit: torch.Tensor,
        mono: torch.Tensor,
        mono3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The unscaled channel moments ``A⁰, A¹, A², A³`` (spec §3.4–§3.6).

        Args:
            scalars: Normalised scalar state ``ĥ = LN_in(h)`` ``(N, H)``.
            vectors: Sender vectors ``V`` ``(N, c, 3)``; ``None`` in the first layer.
            tensors: Sender rank-2 tensors ``T`` ``(N, c, 6)``; ``None`` in the first layer.
            edge_index: Source/target pairs ``(E, 2)``; the source receives.
            basis: Enveloped radial basis ``(E, n_b)``, zero on dead pairs.
            unit: Unit vectors source → target ``(E, 3)``.
            mono: Monomials ``[1, u, u⊗u]`` ``(E, 10)``.
            mono3: Monomials ``u⊗u⊗u`` ``(E, 10)``.

        Returns:
            ``(A⁰ (N, K), A¹ (N, 3, K), A² (N, 6, K), A³ (N, 10, K))``.
        """
        n, c = scalars.shape[0], self.message_channels
        source, target = edge_index[:, 0], edge_index[:, 1]
        e = self.send(scalars).index_select(0, target)
        if not self.first:
            v_j = vectors.index_select(0, target)
            t_j = tensors.index_select(0, target)
            m2w = mono[:, 4:] * self.w6
            e = torch.cat(
                [e, (v_j * unit[:, None, :]).sum(-1), (t_j * m2w[:, None, :]).sum(-1)], -1
            )
        g = self.amp(e) * self.rad(basis)  # (E, p); the basis kills dead pairs
        p = g.shape[1]
        gamma = (1 + torch.tanh(self.gain(scalars)))[:, None, :]
        P = (
            scatter_sum_compile_safe(
                (mono[:, :, None] * g[:, None, :]).reshape(-1, 10 * p), source, n
            ).view(n, 10, p)
            * gamma
        )
        P3 = (
            scatter_sum_compile_safe(
                (mono3[:, :, None] * g[:, None, :]).reshape(-1, 10 * p), source, n
            ).view(n, 10, p)
            * gamma
        )
        a0 = self.expand0(P[:, 0])
        a1 = F.linear(P[:, 1:4], self.expand1.weight)
        a2 = F.linear(P[:, 4:], self.expand2.weight)
        a3 = F.linear(P3, self.expand3.weight)
        if self.transfer:
            t_u = (t_j.index_select(2, self.idx33).view(-1, c, 3, 3) * unit[:, None, None, :]).sum(
                -1
            )  # (E, c, 3)
            q1, q2, q3, q4 = (
                (self.transfer_amp(e) * self.transfer_rad(basis)).view(-1, 4, c).unbind(1)
            )
            ux, uy, uz = unit[:, None, 0], unit[:, None, 1], unit[:, None, 2]
            vx, vy, vz = v_j.unbind(-1)
            v_u = torch.stack(
                [
                    vx * ux,
                    vy * uy,
                    vz * uz,
                    0.5 * (vx * uy + vy * ux),
                    0.5 * (vx * uz + vz * ux),
                    0.5 * (vy * uz + vz * uy),
                ],
                -1,
            )  # (E, c, 6)
            m1 = torch.cat([q1[:, :, None] * v_j, q2[:, :, None] * t_u], 1)
            m2 = torch.cat([q3[:, :, None] * t_j, q4[:, :, None] * v_u], 1)
            x1 = scatter_sum_compile_safe(m1.reshape(-1, 2 * c * 3), source, n).view(n, 2 * c, 3)
            x2 = scatter_sum_compile_safe(m2.reshape(-1, 2 * c * 6), source, n).view(n, 2 * c, 6)
            a1 = a1 + F.linear(x1.transpose(1, 2), self.transfer1.weight)
            a2 = a2 + F.linear(x2.transpose(1, 2), self.transfer2.weight)
        return a0, a1, a2, a3

    def invariants(
        self, a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, a3: torch.Tensor
    ) -> torch.Tensor:
        """The invariants ``[A⁰, triu G¹, triu G², C, triu G³]`` (spec §3.7).

        Args:
            a0: Scalars ``(N, K)``.
            a1: Vectors ``(N, 3, K)``.
            a2: Symmetric rank-2 tensors ``(N, 6, K)``.
            a3: Symmetric rank-3 tensors ``(N, 10, K)``.

        Returns:
            ``(N, n_f)``, unstandardised.
        """
        n, K = a0.shape[0], self.channels
        a1t = a1.transpose(1, 2)  # (N, K, 3)
        g1 = torch.bmm(a1t, a1).reshape(n, K * K).index_select(1, self.iu)
        g2 = (
            torch.bmm((a2 * self.w6[:, None]).transpose(1, 2), a2)
            .reshape(n, K * K)
            .index_select(1, self.iu)
        )
        # (N, 3, K): T_b v_b
        u = (a2.index_select(1, self.idx33).view(n, 3, 3, K) * a1[:, None, :, :]).sum(2)
        cubic = torch.bmm(a1t, u).reshape(n, K * K)
        g3 = (
            torch.bmm((a3 * self.w10[:, None]).transpose(1, 2), a3)
            .reshape(n, K * K)
            .index_select(1, self.iu)
        )
        return torch.cat([a0, g1, g2, cubic, g3], -1)

    def forward(
        self,
        h: torch.Tensor,
        vectors: torch.Tensor | None,
        tensors: torch.Tensor | None,
        edge_index: torch.Tensor,
        basis: torch.Tensor,
        unit: torch.Tensor,
        mono: torch.Tensor,
        mono3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """One layer: ``(h, V, T) → (h', V', T')``.

        Args:
            h: Scalar state ``(N, H)``.
            vectors: Vector state ``V`` ``(N, c, 3)``; ``None`` in the first layer.
            tensors: Rank-2 state ``T`` ``(N, c, 6)``; ``None`` in the first layer.
            edge_index: Source/target pairs ``(E, 2)``; the source receives.
            basis: Enveloped radial basis ``(E, n_b)``, zero on dead pairs.
            unit: Unit vectors source → target ``(E, 3)``.
            mono: Monomials ``[1, u, u⊗u]`` ``(E, 10)``.
            mono3: Monomials ``u⊗u⊗u`` ``(E, 10)``.

        Returns:
            ``(h' (N, H), V' (N, c, 3), T' (N, c, 6))``; ``V'`` and ``T'`` are
            ``None`` from the last layer.
        """
        n, K, c = h.shape[0], self.channels, self.message_channels
        scalars = self.norm_in(h)  # pre-norm: invariant scalars only, so symmetry-safe
        a0, a1, a2, a3 = self.moments(
            scalars, vectors, tensors, edge_index, basis, unit, mono, mono3
        )
        a0 = a0 / self.moment_scale[0]
        a1 = a1 / self.moment_scale[1]
        a2 = a2 / self.moment_scale[2]
        a3 = a3 / self.moment_scale[3]
        # asinh: logarithmic growth, so products of densities stay tame.
        f = torch.asinh((self.invariants(a0, a1, a2, a3) - self.feature_mean) / self.feature_std)
        # Per-atom RMS bound (spec §3.7): the statistics are frozen at their initial-weight
        # values while the weights train, so ‖f‖ < √n_f is enforced here. Invariants only.
        f = f * torch.rsqrt(1 + f.pow(2).mean(-1, keepdim=True)) * self.invariant_gain
        h = h + self.update2(F.silu(self.update1(torch.cat([scalars, f], -1))))
        if self.last:
            return h, None, None
        gates = self.norm_out(h)
        v = torch.bmm(self.gate1(gates).view(n, c, K), a1.transpose(1, 2)) / math.sqrt(K)
        t = torch.bmm(self.gate2(gates).view(n, c, K), a2.transpose(1, 2)) / math.sqrt(K)
        # Invariant per-atom norms: equivariant, smooth, bounded.
        v = v / torch.sqrt(1 + v.pow(2).sum((1, 2), keepdim=True) / c)
        t = t / torch.sqrt(1 + (t.pow(2) * self.w6).sum((1, 2), keepdim=True) / c)
        return h, v, t

    @torch.no_grad()
    def calibrate(
        self,
        h: torch.Tensor,
        vectors: torch.Tensor | None,
        tensors: torch.Tensor | None,
        edge_index: torch.Tensor,
        basis: torch.Tensor,
        unit: torch.Tensor,
        mono: torch.Tensor,
        mono3: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """Set ``moment_scale``, ``feature_mean``, ``feature_std`` from one batch (spec §3.9).

        Eager only (boolean-mask indexing); never called by :meth:`forward`.

        Args:
            h: Scalar state ``(N, H)`` entering this layer.
            vectors: Vector state ``(N, c, 3)``; ``None`` in the first layer.
            tensors: Rank-2 state ``(N, c, 6)``; ``None`` in the first layer.
            edge_index: Source/target pairs ``(E, 2)``.
            basis: Enveloped radial basis ``(E, n_b)``.
            unit: Unit vectors ``(E, 3)``.
            mono: Monomials ``(E, 10)``.
            mono3: Monomials ``(E, 10)``.
            mask: Real-atom mask ``(N,)`` bool; the statistics run over its rows.
        """
        a0, a1, a2, a3 = self.moments(
            self.norm_in(h), vectors, tensors, edge_index, basis, unit, mono, mono3
        )
        scale = torch.stack(
            [
                a0[mask].pow(2).mean().sqrt(),
                a1[mask].pow(2).sum(1).mean().sqrt(),
                (a2[mask].pow(2) * self.w6[:, None]).sum(1).mean().sqrt(),
                (a3[mask].pow(2) * self.w10[:, None]).sum(1).mean().sqrt(),
            ]
        )
        self.moment_scale.copy_(scale + _SCALE_EPS)
        s = self.moment_scale
        f = self.invariants(a0 / s[0], a1 / s[1], a2 / s[2], a3 / s[3])[mask]
        self.feature_mean.copy_(f.mean(0))
        self.feature_std.copy_(f.std(0) + self.sd_floor)
