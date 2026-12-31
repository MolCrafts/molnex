"""Shared helpers (numpy/scipy only). Split-optimised ("share") nuclear-norm bound and reference functionals.

Bound:  Tr|X| <= G(Lam) = 1/2 Tr Lam + 1/2 Tr(X U),  Lam U + U Lam = 2 X,  for ANY Lam > 0.
Lam = sum_c P_c C_c C_c^T P_c^T over a family of (possibly overlapping) clusters c.
Atom clusters, Lam_i = sqrt([X^2]_ii) with the *arithmetic* mean of inverses gives the old atom-pinched functional.
Primal form: Tr|X| <= min_{sum_c (R_c + R_c^T) = X} 2 sum_c ||R_c||_*  (R_c supported on the rows of cluster c).
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

def G_of_Lam(X, Lam):
    l, V = np.linalg.eigh(Lam); l = l.clip(1e-13)
    Xt = V.T @ X @ V; Ut = 2 * Xt / (l[:, None] + l[None, :])
    return 0.5 * l.sum() + 0.5 * (Xt * Ut).sum(), V @ Ut @ V.T

def psqrt(A):
    w, v = np.linalg.eigh((A + A.T) / 2); return (v * np.sqrt(w.clip(0))) @ v.T

def atom_level(X, blocks):
    M = X @ X; return sum(np.sqrt(np.linalg.eigvalsh(M[np.ix_(b, b)]).clip(0)).sum() for b in blocks)

def share_min(X, clusters, x0=None):
    """min over Lam = sum_c C_c C_c^T of G. Returns (G, U, Lam, x)."""
    n = len(X); M = X @ X; sizes = [len(c) for c in clusters]
    def build(x):
        Lam = np.zeros((n, n)); Cs = []; p = 0
        for c, s in zip(clusters, sizes):
            C = x[p:p + s * s].reshape(s, s); p += s * s; Cs.append(C); Lam[np.ix_(c, c)] += C @ C.T
        return Lam, Cs
    def f(x):
        Lam, Cs = build(x); g, U = G_of_Lam(X, Lam); W = np.eye(n) - U @ U
        return g, np.concatenate([(W[np.ix_(c, c)] @ C).ravel() for c, C in zip(clusters, Cs)])
    if x0 is None:
        cover = np.zeros(n)
        for c in clusters: cover[c] += 1
        x0 = np.concatenate([psqrt(psqrt(M[np.ix_(c, c)]) / np.sqrt(np.outer(cover[c], cover[c]))).ravel() for c in clusters])
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-9})
    Lam, _ = build(r.x); g, U = G_of_Lam(X, Lam)
    return g, U, Lam, r.x

def share_mm(X, blocks, K):
    """K majorise-minimise sweeps for disjoint atom blocks starting from Lam_i = sqrt([X^2]_ii).
    Every iterate is a rigorous bound; returns list of G after 0..K sweeps."""
    n = len(X); M = X @ X; Lam = np.zeros((n, n))
    for b in blocks: Lam[np.ix_(b, b)] = psqrt(M[np.ix_(b, b)])
    out = []
    for k in range(K + 1):
        g, U = G_of_Lam(X, Lam); out.append(g)
        U2 = U @ U
        for b in blocks:
            L = Lam[np.ix_(b, b)]; Lam[np.ix_(b, b)] = psqrt(L @ U2[np.ix_(b, b)] @ L)
    return out

def krylov2(X, blocks, levels=2):
    """Review candidate (a): sum_i Tr [sqrt(Q^T M Q)]_11, Q = orthonormal basis of span{P_i, M P_i, ...}."""
    M = X @ X; n = len(X); tot = 0.0
    for b in blocks:
        P = np.zeros((n, len(b))); P[b, range(len(b))] = 1; K = [P]
        for _ in range(levels - 1): K.append(M @ K[-1])
        Q = P
        for Kk in K[1:]:
            R = Kk - Q @ (Q.T @ Kk); R -= Q @ (Q.T @ R); u, s, _ = np.linalg.svd(R, full_matrices=False)
            Q = np.hstack([Q, u[:, s > 1e-9 * max(1.0, s.max())]])
        tot += np.trace(psqrt(Q.T @ M @ Q)[:len(b), :len(b)])
    return tot

def pair2(X, blocks):
    """old second-order block-pair correction (not a bound)."""
    M = X @ X; ev = [np.linalg.eigh(M[np.ix_(b, b)]) for b in blocks]; l0 = sum(np.sqrt(w.clip(0)).sum() for w, _ in ev); l2 = 0.0
    for i in range(len(blocks)):
        for k in range(i + 1, len(blocks)):
            C = ev[i][1].T @ M[np.ix_(blocks[i], blocks[k])] @ ev[k][1]
            sa, sb = np.sqrt(ev[i][0].clip(1e-12))[:, None], np.sqrt(ev[k][0].clip(1e-12))[None]
            l2 += (C**2 / (2 * sa * sb * (sa + sb))).sum()
    return l0 - l2

def canonical(H, N, absfun):
    """F = max_mu [1/2 Tr X - 1/2 absfun(X) + mu N]; absfun(X) >= Tr|X| gives F <= exact."""
    w = np.linalg.eigvalsh(H); n = len(H)
    f = lambda mu: -(0.5 * (np.trace(H) - mu * n) - 0.5 * absfun(H - mu * np.eye(n)) + mu * N)
    r = minimize_scalar(f, bounds=(w[0] - 1, w[-1] + 1), method="bounded", options={"xatol": 1e-9})
    return -r.fun, r.x

def chain(n, closed=False):
    H = np.zeros((n, n))
    for i in range(n - 1 + closed): H[i, (i + 1) % n] = H[(i + 1) % n, i] = -1
    return H

def sk(e, ss, sp, pps, ppp):
    B = np.zeros((4, 4)); B[0, 0] = ss; B[0, 1:] = sp * e; B[1:, 0] = -sp * e
    B[1:, 1:] = ppp * np.eye(3) + (pps - ppp) * np.outer(e, e); return B

def ethylene(phi, es=-17.5, ep=-9.0, eh=-13.6, a=-6.5, b=-6.2, cc=(-5.0, 4.7, 5.5, -1.55)):
    """identical to pinch_check3.ethylene"""
    t = np.radians(120.0); H = np.zeros((12, 12)); H[0, 0] = H[4, 4] = es
    for o in (1, 2, 3, 5, 6, 7): H[o, o] = ep
    B = sk(np.array([0, 0, 1.0]), *cc); H[:4, 4:8] = B; H[4:8, :4] = B.T
    for c, sgn, off in ((0, -1, 0.0), (1, 1, phi)):
        for k in range(2):
            az = np.radians(180 * k + off); e = np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), -sgn * np.cos(t)])
            j = 8 + 2 * c + k; v = np.r_[a, b * e]; H[4 * c:4 * c + 4, j] = v; H[j, 4 * c:4 * c + 4] = v; H[j, j] = eh
    return H, [[0, 1, 2, 3], [4, 5, 6, 7]] + [[i] for i in range(8, 12)]
