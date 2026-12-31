"""Overlap: a potential built from one learned atomic density (prototype, untrained).

Every atom carries a small anisotropic density: ``S`` Gaussian shells, each
with a charge, a dipole and a traceless quadrupole coefficient. Three things
are computed from it and nothing else carries information between atoms:

1. **Short range: overlap embedding.** The Gaussian overlap integrals of the
   neighbours' densities with an atom's own probe shells, to second order in
   the probe (value, gradient, traceless Hessian), are closed forms of the
   pair vector. Their rotation invariants are the only descriptor. There is
   no message-passing network and no spherical-tensor product: the first pass
   uses the bare element densities, its moments deform each atom's density
   (dipole and quadrupole are invariant coefficients times the atom's own
   overlap moments, so they rotate with the environment), and a second pass
   over the deformed densities gives the atom energy.
2. **Long range: explicit Coulomb.** Gaussian charges and point dipoles
   interact through the Gaussian-damped Coulomb kernel over all pairs, no
   cutoff and no switching between a short and a long part.
3. **The seam: a convex charge functional.** The charges are not a
   prediction head. Each atom has a convex energy ``u_i(q)`` (linear,
   quadratic and softplus terms with non-negative weights) whose parameters
   come from the overlap descriptor, and the charges minimise
   ``sum_i u_i(q_i) + 1/2 q J q + q . v_dipole`` at fixed total charge.
   ``J`` (Gaussian Coulomb with its self term) is positive definite, so the
   minimiser is unique. A fixed number of monotone descent steps, part of
   the differentiated graph, approach it, so energy and force stay consistent
   at any step count.

Switches (a switched-off module is not computed): ``electrostatics``,
``multipole_order`` (0 charges, 1 with dipoles), ``response`` (extra descent steps
of the charge functional after the first), ``deform`` (second overlap pass).

The charge of every fragment is zero when the frame carries ``atoms.frag``
(no charge moves between molecules, so separated molecules do not interact);
without it the graph is one fragment.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential

KE = 14.399645  # e^2 / (4 pi eps0) in eV Å
NUM_SPECIES = 10  # species codes 0..9 (elements, or the role codes of data.ROLES)


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class Overlap(Potential):
    """See the module docstring.

    Args:
        shells: Gaussian shells ``S`` per atom (source and probe).
        moments: Channels ``m`` the overlap moments are projected to before
            the invariants are formed.
        hidden: MLP width.
        softplus: Softplus terms of the convex charge energy.
        r_cut: Range of the overlap embedding [Å].
        electrostatics: Explicit Coulomb and the charge functional.
        multipole_order: 0 charges, 1 charges and dipoles.
        response: Extra descent steps of the charge minimisation.
        max_fragments: Fragment ids the constraint block holds.
        deform: Second overlap pass over the deformed densities.
        scale: Energy scale of the atom-energy network [eV].
    """

    def __init__(
        self,
        *,
        shells: int = 3,
        moments: int = 6,
        hidden: int = 64,
        softplus: int = 4,
        r_cut: float = 5.0,
        electrostatics: bool = True,
        multipole_order: int = 1,
        response: int = 2,
        deform: bool = True,
        max_fragments: int = 2,
        scale: float = 1.0,
        dtype: torch.dtype = torch.float32,
        wrt=(),
    ) -> None:
        super().__init__()
        S, m = shells, moments
        self.S, self.m, self.K, self.r_cut = S, m, softplus, r_cut
        self.electrostatics, self.multipole_order = electrostatics, multipole_order
        self.response, self.deform, self.scale = response, deform, scale
        self.max_fragments = max_fragments
        C = S * S
        ninv = C + 3 * m * m
        width0 = torch.linspace(0.45, 1.2, S)
        self.raw_width = nn.Parameter(torch.log(torch.expm1(width0)).repeat(NUM_SPECIES, 1))  # (species, S)
        self.q0 = nn.Parameter(torch.ones(NUM_SPECIES, S))
        self.embed = nn.Embedding(NUM_SPECIES, 16)
        self.inv_scale = nn.Parameter(torch.zeros(2, ninv))  # log scale of the invariants, per pass
        self.proj = nn.ParameterList(nn.Parameter(torch.randn(2, m, C) / math.sqrt(C)) for _ in range(2))  # per pass: vector, tensor
        self.feat = mlp(16 + ninv, hidden, hidden)
        self.deformation = nn.Linear(hidden, S + 3 * S * m)
        self.atom = mlp(hidden + ninv, hidden, 1)
        self.charge = nn.Linear(hidden, 2 + softplus)  # chi, raw eta, softplus offsets
        self.raw_weight = nn.Parameter(torch.full((softplus,), -2.0))
        self.slope = nn.Parameter(torch.linspace(-4.0, 4.0, softplus))
        self.raw_size = nn.Parameter(torch.full((NUM_SPECIES,), 0.5413))  # charge width, softplus -> 1.0 Å
        self.dipole = nn.Parameter(torch.zeros(S))  # physical dipole = sum_s dipole[s] * p[s]
        self.to(dtype)
        self._derivative = Derivative(self.energy, wrt=wrt)

    # ------------------------------------------------------------ overlap pass

    def _moments(self, y, r, mask, gamma, q, p, Q):
        """Overlap moments of the neighbours' densities at every atom.

        Args:
            y: ``x_j - x_i`` ``(B, n, n, 3)``; r: its norm with a unit diagonal; mask: ``(n, n)`` off-diagonal.
            gamma: ``1 / (w_t(i)^2 + w_s(j)^2)`` ``(n, n, S, S)``.
            q: ``(B, n, S)``; p: ``(B, n, S, 3)`` or None; Q: ``(B, n, S, 3, 3)`` or None.

        Returns:
            ``n0 (B, n, C)``, ``n1 (B, n, C, 3)``, ``n2 (B, n, C, 3, 3)`` (traceless), ``C = S * S``.
        """
        B, n = y.shape[:2]
        t = (r / self.r_cut).clamp(max=1.0)
        cut = (1.0 - t * t) ** 3 * mask  # C2 at r_cut
        g = gamma[None]  # (1, i, j, T, S)
        G = torch.exp(-g * (r * r)[..., None, None]) * cut[..., None, None]
        yv = y[:, :, :, None, None, :]  # (B, i, j, 1, 1, 3)
        c0 = q[:, None, :, None, :]  # source coefficients on (B, 1, j, 1, S)
        a0 = c0
        a1 = 2 * g * c0
        a2 = 4 * g * g * c0
        vec = torch.zeros_like(yv)
        ten = None
        if p is not None:
            pv = p[:, None, :, None, :, :]
            py = (pv * yv).sum(-1)
            Qm = Q[:, None, :, None, :, :, :]
            Qy = (Qm * yv[..., None, :]).sum(-1)
            yQy = (Qy * yv).sum(-1)
            a0 = a0 + 2 * g * py + 2 * g**2 * yQy
            a1 = a1 + 4 * g**2 * py + 4 * g**3 * yQy
            a2 = a2 + 8 * g**3 * py + 8 * g**4 * yQy
            g1 = g[..., None]
            vec = -2 * g1 * pv - 4 * g1**2 * Qy
            g2 = g1[..., None]
            sym = lambda a, b: a[..., :, None] * b[..., None, :] + b[..., :, None] * a[..., None, :]
            ten = -4 * g2**2 * sym(yv, pv) + 4 * g2**2 * Qm - 8 * g2**3 * sym(yv, Qy)
        n0 = (G * a0).sum(2).flatten(-2)
        n1 = (G[..., None] * (a1[..., None] * yv + vec)).sum(2).flatten(2, 3)
        yy = yv[..., :, None] * yv[..., None, :]
        T = a2[..., None, None] * yy
        if ten is not None:
            T = T + ten
        n2 = (G[..., None, None] * T).sum(2).flatten(2, 3)
        eye = torch.eye(3, dtype=y.dtype, device=y.device)
        n2 = n2 - n2.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * eye / 3.0
        return n0, n1, n2

    def _invariants(self, k: int, n0, n1, n2):
        """Invariants ``(B, n, C + 3 m^2)`` and the projected moments ``a1 (B, n, m, 3)``, ``a2 (B, n, m, 3, 3)``."""
        a1 = torch.einsum("mc,bnca->bnma", self.proj[k][0], n1)
        a2 = torch.einsum("mc,bncad->bnmad", self.proj[k][1], n2)
        g1 = torch.einsum("bnma,bnka->bnmk", a1, a1).flatten(-2)
        g2 = torch.einsum("bnmad,bnkad->bnmk", a2, a2).flatten(-2)
        g3 = torch.einsum("bnma,bnkad,bnmd->bnmk", a1, a2, a1).flatten(-2)
        inv = torch.cat([n0, g1, g2, g3], dim=-1) * torch.exp(self.inv_scale[k])
        return torch.asinh(inv), a1, a2  # asinh: linear near zero, logarithmic for close contacts

    # ----------------------------------------------------------------- charges

    def _charges(self, par, J, vd, member):
        """Minimiser of ``sum u_i(q_i) + 1/2 q J q + q . vd`` with zero charge on every fragment; returns ``(q, energy)``.

        The iteration is ``q <- q - M^-1 grad`` projected on the constraints,
        with ``M = diag(max u_i'') + J`` a fixed upper bound of the Hessian
        (the softplus curvature is at most ``a^2 / 4``). A step with a
        majorising matrix never increases a convex functional, so the
        iteration descends monotonically from any start without a line search,
        and the one factorisation of ``M`` serves every step.

        Args:
            par: ``(B, n, 2 + K)`` atom parameters; J: ``(B, n, n)``; vd: ``(B, n)``;
            member: ``(n, F)`` one-hot fragment membership (empty columns allowed).
        """
        chi, eta, off = par[..., 0], nn.functional.softplus(par[..., 1]) + 2.0, par[..., 2:]
        w, a = nn.functional.softplus(self.raw_weight), self.slope
        B, n = chi.shape
        F = member.shape[1]

        def u(q):
            return chi * q + 0.5 * eta * q * q + (w * nn.functional.softplus(a * q[..., None] + off)).sum(-1)

        def du(q):
            return chi + eta * q + (w * a * torch.sigmoid(a * q[..., None] + off)).sum(-1)

        bound = eta + 0.25 * (w * a * a).sum()
        M = torch.diag_embed(bound) + (J if self.electrostatics else 0.0)
        Cm = member[None].expand(B, -1, -1)
        empty = torch.diag_embed((member.sum(0) == 0).to(J.dtype))[None].expand(B, -1, -1)
        # bordered system: M dq - C dlam = -grad, C^T dq = 0
        A = torch.cat([torch.cat([M, -Cm], dim=2), torch.cat([Cm.transpose(1, 2), empty], dim=2)], dim=1)
        lu, piv = torch.linalg.lu_factor(A)
        q = torch.zeros_like(chi)
        pad = torch.zeros(B, F, dtype=q.dtype, device=q.device)
        for _ in range(self.response + 1):
            grad = du(q)
            if self.electrostatics:
                grad = grad + (J @ q[..., None])[..., 0] + vd
            q = q + torch.linalg.lu_solve(lu, piv, torch.cat([-grad, pad], dim=1)[..., None])[:, :n, 0]
        e = u(q).sum(-1)
        if self.electrostatics:
            e = e + 0.5 * (q[:, None, :] @ J @ q[..., None])[:, 0, 0] + (q * vd).sum(-1)
        return q, e

    # ------------------------------------------------------------------ energy

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` and ``graphs.energy`` ``(B,)``.

        Reads ``atoms.pos`` and ``atoms.Z`` (every graph the same species
        sequence: the benchmark's static batches). ``graphs.energy`` is the
        atom energies plus the charge functional and the dipole-dipole term.
        """
        B = frame["graphs"].batch_size[0]
        pos = frame["atoms", "pos"]
        n = pos.shape[0] // B
        x = pos.reshape(B, n, 3)
        z = frame["atoms", "Z"][:n]
        S = self.S
        eye = torch.eye(n, dtype=x.dtype, device=x.device)
        mask = 1.0 - eye
        y = x[:, None, :, :] - x[:, :, None, :]
        r = (y.square().sum(-1) + eye).sqrt()
        width = nn.functional.softplus(self.raw_width)[z]  # (n, S)
        gamma = 1.0 / (width[:, None, :, None] ** 2 + width[None, :, None, :] ** 2)  # (i, j, T, S)

        q0 = self.q0[z][None].expand(B, -1, -1)
        inv, a1, a2 = self._invariants(0, *self._moments(y, r, mask, gamma, q0, None, None))
        emb = self.embed(z)[None].expand(B, -1, -1)
        h = self.feat(torch.cat([emb, inv], dim=-1))
        p = None
        if self.deform:
            d = self.deformation(h)
            coef = d[..., S:].reshape(B, n, 3, S, self.m)
            p = torch.einsum("bnsm,bnma->bnsa", coef[:, :, 0], a1)
            outer = a1[..., :, None] * a1[..., None, :]
            outer = outer - outer.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * torch.eye(3, dtype=x.dtype, device=x.device) / 3.0
            Q = torch.einsum("bnsm,bnmad->bnsad", coef[:, :, 1], a2) + torch.einsum("bnsm,bnmad->bnsad", coef[:, :, 2], outer)
            inv, _, _ = self._invariants(1, *self._moments(y, r, mask, gamma, q0 + d[..., :S], p, Q))
        atom = self.scale * self.atom(torch.cat([h, inv], dim=-1))[..., 0]
        total = atom.sum(-1)
        if self.electrostatics:
            size = nn.functional.softplus(self.raw_size)[z]
            sigma = (size[:, None] ** 2 + size[None, :] ** 2).sqrt()
            erf = torch.erf(r / sigma)
            gau = 2.0 / (math.sqrt(math.pi) * sigma) * torch.exp(-((r / sigma) ** 2))
            J = KE * (erf / r * mask + 2.0 / (math.sqrt(math.pi) * sigma) * eye)  # diagonal: the r -> 0 limit, which makes J positive definite
            vd = torch.zeros_like(atom)
            if self.multipole_order >= 1 and p is not None:
                mu = torch.einsum("s,bnsa->bna", self.dipole, p)
                u = y / r[..., None]
                f1 = (gau / r - erf / r**2) * mask
                f2 = (-2.0 * gau / sigma**2 - 2.0 * gau / r**2 + 2.0 * erf / r**3) * mask
                ai = (mu[:, :, None] * u).sum(-1)  # mu_i . u_ij
                bj = (mu[:, None] * u).sum(-1)  # mu_j . u_ij
                vd = KE * (f1 * bj).sum(2)
                dd = (mu[:, :, None] * mu[:, None]).sum(-1)
                total = total - 0.5 * KE * (f2 * ai * bj + f1 / r * (dd - ai * bj)).sum((1, 2))
            keys = frame.keys(include_nested=True)
            frag = frame["atoms", "frag"][:n] if ("atoms", "frag") in keys else torch.zeros_like(z)
            member = nn.functional.one_hot(frag, self.max_fragments).to(x.dtype)
            charge, e = self._charges(self.charge(h), J, vd, member)
            total = total + e
            frame["atoms", "charge"] = charge.reshape(-1)
        frame["atoms", "energy"] = atom.reshape(-1)
        frame["graphs", "energy"] = total
        return frame
