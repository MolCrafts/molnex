"""Anchor: a topology-anchored local-frame potential with an explicit multipole interaction.

Prototype of the physics-configurable energy contract

    E = sum_fragments E_intra  +  U_perm (damped charge / dipole electrostatics)
        +  U_ind (direct induction)  +  E_overlap (learned short-range multipole kernel)

No spherical-tensor algebra and no message passing between molecules:

* **Local frames from the bonded topology.** Every atom carries an orthonormal
  frame built from two bonded reference directions (the AMOEBA local-frame
  construction, Ren & Ponder, J. Phys. Chem. B 107, 5933 (2003)). Geometry
  expressed in these frames is rotation invariant, so the intramolecular
  network is a plain MLP message passing over invariant numbers, and anything
  it predicts in the frame (dipoles, quadrupoles) rotates with the molecule.
  A frame whose x axis is fixed only up to sign by the topology (formaldehyde
  C and O: two equivalent hydrogens) is averaged over both signs, which keeps
  the energy invariant under exchange of the equivalent atoms.
* **Monomer properties, pairwise physics.** The intramolecular network never
  sees the other molecule. It writes, per atom, an energy, a physical charge
  (fragment-neutral), a physical dipole, a polarizability, and ``K`` channels
  of abstract multipoles (charge, dipole, quadrupole). Molecules interact only
  through closed-form pair terms of these: Gaussian-damped Coulomb between the
  physical moments, direct induction in the field of the other molecule's
  permanent moments, and a short-range kernel that contracts the abstract
  multipoles of a pair with the 14 rotation invariants of two multipole sets
  and the separation axis (the terms of a multipole expansion through
  quadrupole-quadrupole), with learned radial coefficients.

Every module is an independent switch (``electrostatics``, ``multipole_order``,
``polarization``, ``overlap``); a switched-off module is not computed.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential

KE = 14.399645  # e^2 / (4 pi eps0) in eV Å

# Atom tables of the two molecules, in the fixed atom order of the data:
# formaldehyde C O H H; methanol C O H H H H(hydroxyl).
# ``z``: atom the z axis points to; ``x``: the x reference is pos[p] - pos[q];
# ``flip``: the x reference changes sign under exchange of equivalent atoms.
MOLECULES = {
    4: dict(z=[1, 0, 0, 0], p=[2, 2, 1, 1], q=[3, 3, 2, 3], flip=[1, 1, 0, 0], roles=[0, 1, 2, 2]),
    6: dict(z=[1, 0, 0, 0, 0, 1], p=[5, 5, 1, 1, 1, 0], q=[0, 1, 2, 3, 4, 5], flip=[0] * 6, roles=[3, 4, 5, 5, 5, 6]),
}
SYSTEMS = {4: (4,), 6: (6,), 10: (4, 6), 12: (6, 6)}
NUM_ROLES = 7


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Anchor(Potential):
    """See the module docstring.

    Args:
        width: Atom feature width.
        layers: Intramolecular message-passing layers.
        hidden: Width of the message MLP.
        channels: Abstract multipole channels ``K`` of the short-range kernel.
        num_radial: Gaussian radial functions (intra and inter).
        r_cut: Range of the learned short-range kernel [Å].
        electrostatics: Explicit permanent electrostatics.
        multipole_order: 0 charges, 1 charges and dipoles.
        polarization: ``"off"`` or ``"direct"``.
        overlap: Learned short-range multipole kernel.
        scale: Energy scale of the learned terms [eV].
        wrt: Derivative keys, as every molnex potential.
    """

    def __init__(
        self,
        *,
        width: int = 64,
        layers: int = 3,
        hidden: int = 64,
        channels: int = 8,
        num_radial: int = 16,
        r_cut: float = 6.0,
        electrostatics: bool = True,
        multipole_order: int = 1,
        polarization: str = "direct",
        overlap: bool = True,
        scale: float = 1.0,
        dtype: torch.dtype = torch.float32,
        wrt=(),
    ) -> None:
        super().__init__()
        self.width, self.channels, self.r_cut = width, channels, r_cut
        self.electrostatics, self.multipole_order = electrostatics, multipole_order
        self.polarization, self.overlap = polarization, overlap
        self.scale = scale
        self.embed = nn.Embedding(NUM_ROLES, width)
        geo = num_radial + 15  # radial, direction in both frames, relative rotation
        self.message = nn.ModuleList(mlp(2 * width + geo, hidden, width) for _ in range(layers))
        self.update = nn.ModuleList(mlp(2 * width, hidden, width) for _ in range(layers))
        self.read = mlp(width, hidden, 1 + 9 * channels)
        self.phys = mlp(width, hidden, 5)  # charge, dipole (3), polarizability
        self.pair_in = nn.Linear(width, 16)
        self.kernel = mlp(num_radial + 32, hidden, 14 * channels)
        self.register_buffer("mu_intra", torch.linspace(0.7, 4.5, num_radial))
        self.register_buffer("mu_inter", torch.linspace(0.8, r_cut, num_radial))
        self.raw_sigma = nn.Parameter(torch.tensor(0.5413))  # softplus -> 1.0 Å
        for n, m in MOLECULES.items():
            for k in ("z", "p", "q", "roles"):
                self.register_buffer(f"{k}{n}", torch.tensor(m[k]), persistent=False)
            sign = torch.ones(2 if any(m["flip"]) else 1, n)
            if any(m["flip"]):
                sign[1] -= 2.0 * torch.tensor(m["flip"])
            self.register_buffer(f"sign{n}", sign, persistent=False)
        self.to(dtype)
        self._derivative = Derivative(self.energy, wrt=wrt)

    # ---------------------------------------------------------------- monomer

    def _frames(self, x: torch.Tensor, n: int) -> torch.Tensor:
        """Local frames ``(M, V, n, 3, 3)`` (rows are the axes) of ``x`` ``(M, n, 3)``."""
        ez = nn.functional.normalize(x[:, getattr(self, f"z{n}")] - x, dim=-1)
        ref = x[:, getattr(self, f"p{n}")] - x[:, getattr(self, f"q{n}")]
        ex = nn.functional.normalize(ref - (ref * ez).sum(-1, keepdim=True) * ez, dim=-1)
        ey = torch.linalg.cross(ez, ex)
        s = getattr(self, f"sign{n}")[None, :, :, None]  # (1, V, n, 1)
        return torch.stack([ex[:, None] * s, ey[:, None] * s, ez[:, None].expand(-1, s.shape[1], -1, -1)], dim=-2)

    def _monomer(self, x: torch.Tensor, n: int):
        """Per-atom outputs of one molecule type.

        Args:
            x: Positions ``(M, n, 3)``.

        Returns:
            ``e (M, n)``, features ``h (M, n, w)``, abstract multipoles
            ``q (M, n, K)``, ``d (M, n, K, 3)``, ``Q (M, n, K, 3, 3)`` and the
            physical ``charge (M, n)``, ``dipole (M, n, 3)``, ``alpha (M, n)``,
            the tensors in the global frame.
        """
        M, K = x.shape[0], self.channels
        R = self._frames(x, n)  # (M, V, n, 3, 3)
        V = R.shape[1]
        d = x[:, None, :, :] - x[:, :, None, :]  # (M, i, j, 3) = x_j - x_i
        eye = torch.eye(n, dtype=x.dtype, device=x.device)
        r = (d.square().sum(-1) + eye).sqrt()
        u = (d / r[..., None])[:, None]  # (M, 1, i, j, 3)
        ui = torch.einsum("mviac,mvijc->mvija", R, u.expand(-1, V, -1, -1, -1))
        uj = -torch.einsum("mvjac,mvijc->mvija", R, u.expand(-1, V, -1, -1, -1))
        rot = torch.einsum("mviac,mvjbc->mvijab", R, R).flatten(-2)
        rbf = torch.exp(-((r[..., None] - self.mu_intra) ** 2) * 8.0)[:, None].expand(-1, V, -1, -1, -1)
        geo = torch.cat([rbf, ui, uj, rot], dim=-1)  # (M, V, n, n, geo)
        h = self.embed(getattr(self, f"roles{n}"))[None, None].expand(M, V, -1, -1)
        mask = (1.0 - eye)[None, None, :, :, None]
        for message, update in zip(self.message, self.update):
            hi = h[:, :, :, None, :].expand(-1, -1, -1, n, -1)
            hj = h[:, :, None, :, :].expand(-1, -1, n, -1, -1)
            m = (message(torch.cat([hi, hj, geo], dim=-1)) * mask).sum(3)
            h = h + update(torch.cat([h, m], dim=-1))
        out = self.read(h)
        e = out[..., 0].mean(1)
        mult = out[..., 1:].reshape(M, V, n, K, 9)
        q = mult[..., 0].mean(1)
        dip = torch.einsum("mviac,mvika->mvikc", R, mult[..., 1:4]).mean(1)
        a, b, c, f, g = mult[..., 4:].unbind(-1)
        Q = torch.stack([torch.stack([a, c, f], -1), torch.stack([c, b, g], -1), torch.stack([f, g, -a - b], -1)], -2)
        Q = torch.einsum("mviac,mvikab,mvibd->mvikcd", R, Q, R).mean(1)
        phys = self.phys(h)
        charge = phys[..., 0].mean(1)
        charge = charge - charge.mean(-1, keepdim=True)  # fragment neutrality
        dipole = torch.einsum("mviac,mvia->mvic", R, phys[..., 1:4]).mean(1)
        alpha = nn.functional.softplus(phys[..., 4].mean(1) - 1.0)
        return e, h.mean(1), q, dip, Q, charge, dipole, alpha

    # ------------------------------------------------------------------ pairs

    def _overlap(self, A, B, hA, hB, u, rbf):
        """Short-range kernel energy ``(Bt, nA, nB)`` of multipoles ``A`` at i and ``B`` at j, ``u`` from i to j."""
        qi, di, Qi = A[0][:, :, None], A[1][:, :, None], A[2][:, :, None]
        qj, dj, Qj = B[0][:, None], B[1][:, None], B[2][:, None]
        uk = u[..., None, :]  # (Bt, i, j, 1, 3)
        ai, bj = (di * uk).sum(-1), (dj * uk).sum(-1)
        Qui, Quj = (Qi * uk[..., None, :]).sum(-1), (Qj * uk[..., None, :]).sum(-1)
        ci, cj = (Qui * uk).sum(-1), (Quj * uk).sum(-1)
        inv = torch.stack(
            [
                qi * qj,
                qi * bj,
                ai * qj,
                (di * dj).sum(-1),
                ai * bj,
                qi * cj,
                ci * qj,
                (di * Quj).sum(-1),
                (Qui * dj).sum(-1),
                ai * cj,
                ci * bj,
                (Qi * Qj).sum((-1, -2)),
                (Qui * Quj).sum(-1),
                ci * cj,
            ],
            dim=-1,
        )  # (Bt, i, j, K, 14)
        nA, nB = hA.shape[1], hB.shape[1]
        feat = torch.cat([rbf, hA[:, :, None].expand(-1, -1, nB, -1), hB[:, None].expand(-1, nA, -1, -1)], dim=-1)
        coef = self.kernel(feat).reshape(inv.shape)
        return (coef * inv).sum((-1, -2))

    def _interaction(self, xA, xB, mA, mB):
        """Interaction energy per atom of A ``(Bt, nA)`` and of B ``(Bt, nB)``."""
        _, hA, qA, dA, QA, cA, pA, alA = mA
        _, hB, qB, dB, QB, cB, pB, alB = mB
        d = xB[:, None, :, :] - xA[:, :, None, :]  # (Bt, i, j, 3)
        r = d.norm(dim=-1)
        u = d / r[..., None]
        pair = torch.zeros_like(r)
        eA = torch.zeros_like(r[:, :, 0])
        eB = torch.zeros_like(r[:, 0, :])
        if self.overlap:
            t = (r / self.r_cut).clamp(max=1.0)
            switch = (1.0 - t**2) ** 2 * (1.0 + 2.0 * t**2)  # C2 at r_cut: 1 - 3t^4 + 2t^6 form
            rbf = torch.exp(-((r[..., None] - self.mu_inter) ** 2) * 6.0)
            pA_, pB_ = self.pair_in(hA), self.pair_in(hB)
            sr = self._overlap((qA, dA, QA), (qB, dB, QB), pA_, pB_, u, rbf)
            sr = sr + self._overlap((qB, dB, QB), (qA, dA, QA), pB_, pA_, -u.transpose(1, 2), rbf.transpose(1, 2)).transpose(1, 2)
            pair = pair + self.scale * switch * sr
        if self.electrostatics:
            sigma = nn.functional.softplus(self.raw_sigma)
            erf = torch.erf(r / sigma)
            g = 2.0 / (math.sqrt(math.pi) * sigma) * torch.exp(-((r / sigma) ** 2))
            f0 = erf / r
            f1 = g / r - erf / r**2
            f2 = -2.0 * g / sigma**2 - 2.0 * g / r**2 + 2.0 * erf / r**3
            qi, qj = cA[:, :, None], cB[:, None, :]
            es = qi * qj * f0
            if self.multipole_order >= 1:
                ai, bj = (pA[:, :, None] * u).sum(-1), (pB[:, None] * u).sum(-1)
                dd = (pA[:, :, None] * pB[:, None]).sum(-1)
                es = es + f1 * (qi * bj - qj * ai) - (f2 * ai * bj + f1 / r * (dd - ai * bj))
            pair = pair + KE * es
            if self.polarization == "direct":
                # field at i (in A) of B's permanent moments, and at j (in B) of A's
                FA = (qj * f1)[..., None] * u
                FB = -(qi * f1)[..., None] * u
                if self.multipole_order >= 1:
                    FA = FA + (f2 * bj)[..., None] * u + (f1 / r)[..., None] * (pB[:, None] - bj[..., None] * u)
                    FB = FB + (f2 * ai)[..., None] * u + (f1 / r)[..., None] * (pA[:, :, None] - ai[..., None] * u)
                eA = eA - 0.5 * KE * alA * FA.sum(2).square().sum(-1)
                eB = eB - 0.5 * KE * alB * FB.sum(1).square().sum(-1)
        return eA + 0.5 * pair.sum(2), eB + 0.5 * pair.sum(1)

    # ----------------------------------------------------------------- energy

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` and ``graphs.energy`` ``(B,)``; reads ``atoms.pos`` only.

        The system is identified by its atom count per graph (4, 6, 10 or 12)."""
        Bt = frame["graphs"].batch_size[0]
        pos = frame["atoms", "pos"]
        n = pos.shape[0] // Bt
        x = pos.reshape(Bt, n, 3)
        sizes = SYSTEMS[n]
        if len(sizes) == 1:
            atom = self.scale * self._monomer(x, n)[0]
        else:
            nA, nB = sizes
            xA, xB = x[:, :nA], x[:, nA:]
            if nA == nB:  # both molecules through the network in one batch
                both = self._monomer(torch.cat([xA, xB]), nA)
                mA, mB = [t[:Bt] for t in both], [t[Bt:] for t in both]
            else:
                mA, mB = self._monomer(xA, nA), self._monomer(xB, nB)
            iA, iB = self._interaction(xA, xB, mA, mB)
            atom = torch.cat([self.scale * mA[0] + iA, self.scale * mB[0] + iB], dim=1)
        frame["atoms", "energy"] = atom.reshape(-1)
        frame["graphs", "energy"] = atom.sum(1)
        return frame
