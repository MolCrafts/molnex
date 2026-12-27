"""Local-modulus (LM) bond functional: numpy reference implementation.
E_gc(mu) = 2*sum_{eps<mu}(eps-mu) = Tr(Ht) - Tr|Ht|, Ht = H - mu.
Level 1:  Tr|Ht| <= min_{Lam block-diag >0} [ 1/2 Tr Lam + <Ht, S_Lam^{-1} Ht> ],  S_Lam X = Lam X + X Lam.
Level k:  fragment relaxation  min <Ht,P>, 0<=P_F<=1 for every fragment F  (ADMM).
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.linalg import block_diag

def exact_gc(H, mu):
    w = np.linalg.eigvalsh(H - mu*np.eye(len(H)))
    return 2*w[w < 0].sum()

def exact_N(H, ne):
    w = np.linalg.eigvalsh(H)
    return 2*w[:ne//2].sum()

def exact_P(H, ne):
    w, v = np.linalg.eigh(H)
    return v[:, :ne//2] @ v[:, :ne//2].T

def fs_gc(H, blocks, mu):
    """matrix second-moment (pinching) bound: Tr|Ht| <= sum_i Tr sqrt((Ht^2)_ii)"""
    Ht = H - mu*np.eye(len(H)); H2 = Ht @ Ht; s = 0
    for b in blocks:
        w = np.linalg.eigvalsh(H2[np.ix_(b, b)]); s += np.sqrt(np.clip(w, 0, None)).sum()
    return np.trace(Ht) - s

def _sylv(Lams, blocks, Ht):
    n = len(Ht); U = np.zeros((n, n)); lam = np.zeros(n)
    for b, L in zip(blocks, Lams):
        w, v = np.linalg.eigh(L); U[np.ix_(b, b)] = v; lam[b] = w
    W = U.T @ Ht @ U
    Pt = W/(lam[:, None] + lam[None, :])
    return U @ Pt @ U.T          # solves Lam P + P Lam = Ht

def l1_G(Lams, blocks, Ht):
    P = _sylv(Lams, blocks, Ht)
    G = 0.5*sum(np.trace(L) for L in Lams) + np.sum(Ht*P)
    return G, P

def l1_solve(H, blocks, mu, Lam0=None, tol=1e-10, method='lbfgs', maxit=500, damp=1.0, hist=None):
    """returns E_gc, Lams, P (P = deviation: density matrix per spin = 1/2 - P)"""
    n = len(H); Ht = H - mu*np.eye(n)
    if Lam0 is None:   # FS start: Lam_i = sqrt((Ht^2)_ii)
        H2 = Ht @ Ht; Lam0 = []
        for b in blocks:
            w, v = np.linalg.eigh(H2[np.ix_(b, b)]); Lam0.append((v*np.sqrt(np.clip(w, 1e-8, None))) @ v.T)
    if method == 'fp':   # scaling-type fixed point  Lam <- 2 sqrt(Lam M Lam),  M=(P^2)_ii
        Lams = [L.copy() for L in Lam0]
        for it in range(maxit):
            P = _sylv(Lams, blocks, Ht); P2 = P @ P; err = 0; new = []
            for b, L in zip(blocks, Lams):
                M = P2[np.ix_(b, b)]; err = max(err, np.abs(M - 0.25*np.eye(len(b))).max())
                w, v = np.linalg.eigh(L @ M @ L); Ln = 2*(v*np.sqrt(np.clip(w, 1e-16, None))) @ v.T
                new.append((1-damp)*L + damp*Ln)
            if hist is not None:
                hist.append((np.trace(Ht) - (0.5*sum(np.trace(L) for L in Lams) + np.sum(Ht*P)), err))
            if err < tol: break
            Lams = new
        G, P = l1_G(Lams, blocks, Ht)
        return np.trace(Ht) - G, Lams, P, it+1
    sizes = [len(b) for b in blocks]
    def unpack(x):
        out = []; k = 0
        for s in sizes:
            out.append(x[k:k+s*s].reshape(s, s)); k += s*s
        return out
    def f(x):
        As = unpack(x); Lams = [A @ A.T + 1e-10*np.eye(len(A)) for A in As]
        G, P = l1_G(Lams, blocks, Ht); P2 = P @ P
        g = np.concatenate([(2*(0.5*np.eye(len(b)) - 2*P2[np.ix_(b, b)]) @ A).ravel() for b, A in zip(blocks, As)])
        return G, g
    x0 = np.concatenate([np.linalg.cholesky(L + 1e-9*np.eye(len(L))).ravel() for L in Lam0])
    r = minimize(f, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=20000, ftol=1e-15, gtol=1e-9))
    Lams = [A @ A.T for A in unpack(r.x)]
    G, P = l1_G(Lams, blocks, Ht)
    return np.trace(Ht) - G, Lams, P, r.nit

def canon(fun_gc, ne, lo, hi):
    """E(N) = max_mu [E_gc(mu) + mu*N]  (concave in mu)"""
    r = minimize_scalar(lambda m: -(fun_gc(m) + m*ne), bounds=(lo, hi), method='bounded', options=dict(xatol=1e-7))
    return -r.fun, r.x

def l1_N(H, blocks, ne, lo=None, hi=None):
    w = np.linalg.eigvalsh(H); lo = w[0] if lo is None else lo; hi = w[-1] if hi is None else hi
    E, mu = canon(lambda m: l1_solve(H, blocks, m)[0], ne, lo, hi)
    return E, mu

def fs_N(H, blocks, ne):
    w = np.linalg.eigvalsh(H)
    return canon(lambda m: fs_gc(H, blocks, m), ne, w[0], w[-1])

def frag_gc(H, frags, mu, rho=None, iters=20000, tol=1e-9):
    """fragment relaxation by consensus ADMM. frags: list of index arrays (orbital indices)."""
    n = len(H); Ht = H - mu*np.eye(n)
    cnt = np.zeros((n, n))
    for F in frags: cnt[np.ix_(F, F)] += 1
    assert np.all(cnt[np.abs(Ht) > 1e-12] > 0), "H entry not covered by a fragment"
    if rho is None: rho = np.abs(Ht).max()
    C = np.where(cnt > 0, Ht/np.maximum(cnt, 1), 0)
    z = 0.5*np.eye(n); us = [np.zeros((len(F), len(F))) for F in frags]
    for it in range(iters):
        acc = np.zeros((n, n)); Xs = []
        for F, u in zip(frags, us):
            ix = np.ix_(F, F); M = z[ix] - u - C[ix]/rho
            w, v = np.linalg.eigh((M+M.T)/2); X = (v*np.clip(w, 0, 1)) @ v.T
            Xs.append(X); acc[ix] += X + u
        znew = np.where(cnt > 0, acc/np.maximum(cnt, 1), 0)
        r = 0
        for k, F in enumerate(frags):
            d = Xs[k] - znew[np.ix_(F, F)]; us[k] += d; r = max(r, np.abs(d).max())
        s = np.abs(znew - z).max(); z = znew
        if r < tol and s < tol: break
    return 2*np.sum(Ht*z), z, it+1

def frag_N(H, frags, ne, **kw):
    w = np.linalg.eigvalsh(H)
    return canon(lambda m: frag_gc(H, frags, m, **kw)[0], ne, w[0], w[-1])

def huckel(n, edges, beta=-1.0, eps=None):
    H = np.zeros((n, n))
    for e in edges:
        i, j = e[0], e[1]; b = e[2] if len(e) > 2 else beta
        H[i, j] = H[j, i] = b
    if eps is not None: H[np.diag_indices(n)] = eps
    return H

def nbrs(H):
    A = (np.abs(H) > 1e-12) & ~np.eye(len(H), dtype=bool)
    return [list(np.nonzero(A[i])[0]) for i in range(len(H))]

def star_frags(atom_blocks, bonds):
    """bonds: list of (i,j) atoms; star fragment for each atom = own orbitals + neighbours'"""
    na = len(atom_blocks); nb = [[] for _ in range(na)]
    for i, j in bonds: nb[i].append(j); nb[j].append(i)
    fr = []
    for i in range(na):
        fr.append(sorted(set(sum([list(atom_blocks[k]) for k in [i]+nb[i]], []))))
    return dedupe(fr)

def bond_frags(atom_blocks, bonds):
    na = len(atom_blocks); nb = [[] for _ in range(na)]
    for i, j in bonds: nb[i].append(j); nb[j].append(i)
    fr = []
    for i, j in bonds:
        ats = set([i, j] + nb[i] + nb[j])
        fr.append(sorted(set(sum([list(atom_blocks[k]) for k in ats], []))))
    return dedupe(fr)

def dedupe(fr):
    sets = [frozenset(f) for f in fr]; out = []
    for s in sorted(set(sets), key=len, reverse=True):
        if not any(s < t or s == t for t in out): out.append(s)
    return [np.array(sorted(s)) for s in out]
