"""Two-centre kernels of multipolar Slater clouds and their contraction with site multipoles (numpy, float64).

A component c of an atomic density sits at position P_c and is
    rho_c(r) = [ N_c - mu_c . grad_r + 1/2 Q_c : grad_r grad_r ] g_b(|r - P_c|),   g_b(r) = b^3/(8 pi) exp(-b r)
(N: electrons, mu: dipole of the electron cloud, Q: second-moment tensor, symmetric; its trace part is a radial term).
For two components i (molecule A) and j (molecule B), R = P_j - P_i, and any scalar two-centre kernel F(R)
(F = O overlap, F = T Coulomb) with the ladder f_n = ((1/R) d/dR)^n F:

    <i|F|j> = [N_i - mu_i.grad + 1/2 Q_i:grad grad][N_j + mu_j.grad + 1/2 Q_j:grad grad] F(R)
      = N_i N_j f0
      + (N_i b1 - N_j a1) f1
      - (a1 b1 f2 + (mu_i.mu_j) f1)
      + 1/2 N_i (qj f2 + tj f1) + 1/2 N_j (qi f2 + ti f1)
      - 1/2 [a1 qj f3 + (a1 tj + 2 mu_i.Q_j.R) f2] + 1/2 [b1 qi f3 + (b1 ti + 2 mu_j.Q_i.R) f2]
      + 1/4 [qi qj f4 + (ti qj + tj qi + 4 R.Q_i.Q_j.R) f3 + (ti tj + 2 Q_i:Q_j) f2]
with a1 = mu_i.R, b1 = mu_j.R, qi = R.Q_i.R, ti = tr Q_i (same for j).
"""
import numpy as np
import kern_gen as G

DEG = 2.5e-3  # |a-b|/(a+b) below which the equal-exponent form + quadratic correction is used
D1 = 0.02


def _ladder(gen, eq, a, b, R):
    a, b, R = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float), np.asarray(R, float))
    s = 0.5 * (a + b)
    d = 0.5 * (a - b)
    near = np.abs(d) < DEG * s
    aa = np.where(near, s * (1 + D1), a)
    bb = np.where(near, s * (1 - D1), b)
    fg = gen(aa, bb, R)
    if not near.any():
        return [np.asarray(f) for f in fg]
    fe = eq(s, R)
    w = (d / (D1 * s)) ** 2
    return [np.where(near, e + w * (g - e), g) for g, e in zip(fg, fe)]


def O_ladder(a, b, R):
    return _ladder(G.O_gen, G.O_eq, a, b, R)


def T_ladder(a, b, R):
    return _ladder(G.T_gen, G.T_eq, a, b, R)


def V_ladder(a, R):
    a, R = np.broadcast_arrays(np.asarray(a, float), np.asarray(R, float))
    return [np.asarray(f) for f in G.V_pt(a, R)]


def C_ladder(R):
    R = np.asarray(R, float)
    return [1 / R, -1 / R**3, 3 / R**5, -15 / R**7, 105 / R**9]


def contract(f, Rv, Ni, mi, Qi, Nj, mj, Qj):
    """All component pairs: Rv (n,m,3) = P_j - P_i; site arrays (n,), (n,3), (n,3,3) and (m,), (m,3), (m,3,3). Returns (n,m)."""
    f0, f1, f2, f3, f4 = f
    Ni = Ni[:, None]; Nj = Nj[None, :]
    a1 = np.einsum("ik,ijk->ij", mi, Rv); b1 = np.einsum("jk,ijk->ij", mj, Rv)
    ab = mi @ mj.T
    qi = np.einsum("ijk,ikl,ijl->ij", Rv, Qi, Rv); qj = np.einsum("ijk,jkl,ijl->ij", Rv, Qj, Rv)
    ti = np.trace(Qi, axis1=1, axis2=2)[:, None]; tj = np.trace(Qj, axis1=1, axis2=2)[None, :]
    QiR = np.einsum("ikl,ijl->ijk", Qi, Rv); QjR = np.einsum("jkl,ijl->ijk", Qj, Rv)
    miQjR = np.einsum("ik,ijk->ij", mi, QjR); mjQiR = np.einsum("jk,ijk->ij", mj, QiR)
    RQQR = np.einsum("ijk,ijk->ij", QiR, QjR)
    QQ = np.einsum("ikl,jkl->ij", Qi, Qj)
    out = Ni * Nj * f0 + (Ni * b1 - Nj * a1) * f1 - (a1 * b1 * f2 + ab * f1)
    out = out + 0.5 * Ni * (qj * f2 + tj * f1) + 0.5 * Nj * (qi * f2 + ti * f1)
    out = out - 0.5 * (a1 * qj * f3 + (a1 * tj + 2 * miQjR) * f2) + 0.5 * (b1 * qi * f3 + (b1 * ti + 2 * mjQiR) * f2)
    out = out + 0.25 * (qi * qj * f4 + (ti * qj + tj * qi + 4 * RQQR) * f3 + (ti * tj + 2 * QQ) * f2)
    return out


def overlap(A, B):
    """Component-pair overlap matrix of two models (dicts with pos, b, N, mu, Q)."""
    Rv = B["pos"][None] - A["pos"][:, None]
    R = np.linalg.norm(Rv, axis=-1)
    return contract(O_ladder(A["b"][:, None], B["b"][None], R), Rv, A["N"], A["mu"], A["Q"], B["N"], B["mu"], B["Q"])


def coulomb(A, B, ZA, RA, ZB, RB):
    """Electrostatic energy between two molecules: point cores (ZA at RA, ZB at RB) + electron clouds A, B."""
    z3 = lambda n: (np.zeros((n, 3)), np.zeros((n, 3, 3)))
    Rv = B["pos"][None] - A["pos"][:, None]; R = np.linalg.norm(Rv, axis=-1)
    ee = contract(T_ladder(A["b"][:, None], B["b"][None], R), Rv, A["N"], A["mu"], A["Q"], B["N"], B["mu"], B["Q"]).sum()
    Rv = B["pos"][None] - RA[:, None]; R = np.linalg.norm(Rv, axis=-1)
    ne1 = contract(V_ladder(B["b"][None], R), Rv, ZA, *z3(len(ZA)), B["N"], B["mu"], B["Q"]).sum()
    Rv = RB[None] - A["pos"][:, None]; R = np.linalg.norm(Rv, axis=-1)
    ne2 = contract(V_ladder(A["b"][:, None], R), Rv, A["N"], A["mu"], A["Q"], ZB, *z3(len(ZB))).sum()
    nn = (ZA[:, None] * ZB[None] / np.linalg.norm(RB[None] - RA[:, None], axis=-1)).sum()
    return nn - ne1 - ne2 + ee


def density(c, pts):
    """Electron density of a model on points (g,3), and the design columns. Returns rho (g,)."""
    out = np.zeros(len(pts))
    for k in range(len(c["b"])):
        s, p, d = basis(c["pos"][k], c["b"][k], pts)
        out += c["N"][k] * s + p @ c["mu"][k] + np.einsum("gkl,kl->g", d, c["Q"][k])
    return out


def basis(P, b, pts):
    """Columns of one component: s (g,), p (g,3) [coefficient mu], d (g,3,3) [coefficient Q, full contraction]."""
    x = pts - P
    r = np.maximum(np.linalg.norm(x, axis=-1), 1e-12)
    g = b**3 / (8 * np.pi) * np.exp(-b * r)
    g1 = -b * g / r
    g2 = b * g * (b * r + 1) / r**3
    p = -g1[:, None] * x
    d = 0.5 * (g2[:, None, None] * x[:, :, None] * x[:, None, :] + g1[:, None, None] * np.eye(3))
    return g, p, d


def potential(c, pts):
    """Electrostatic potential of the electron cloud (positive number density) at points: sum_c L_c V(|r-P|)."""
    out = np.zeros(len(pts))
    for k in range(len(c["b"])):
        x = pts - c["pos"][k]
        r = np.linalg.norm(x, axis=-1)
        v0, v1, v2, _, _ = V_ladder(c["b"][k], r)
        out += c["N"][k] * v0 - v1 * (x @ c["mu"][k]) + 0.5 * (v2 * np.einsum("gk,kl,gl->g", x, c["Q"][k], x) + v1 * np.trace(c["Q"][k]))
    return out
