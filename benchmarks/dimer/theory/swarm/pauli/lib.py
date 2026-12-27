"""Shared toy tight-binding tools (numpy only). Per-spin energies throughout."""
import numpy as np
from scipy.linalg import eigh, sqrtm

def blocks_of(norbs):
    idx = np.cumsum([0] + list(norbs))
    return [list(range(idx[i], idx[i + 1])) for i in range(len(norbs))]

def msqrt(A):
    w, v = np.linalg.eigh((A + A.T) / 2)
    return (v * np.sqrt(w.clip(0))) @ v.T

def mfun(A, f):
    w, v = np.linalg.eigh((A + A.T) / 2)
    return (v * f(w)) @ v.T

def mabs(A):
    return mfun(A, np.abs)

# ---------- toy Slater-Koster model with overlap (extended-Hueckel type) ----------
def sk_block(li, lj, d, f):
    """overlap block between atom i (norb 1 or 4) and j; d = R_j - R_i; f dict of radial values."""
    r = np.linalg.norm(d); l = d / r
    B = np.zeros((4, 4))
    B[0, 0] = f['ss']
    B[0, 1:] = l * f['sp']          # <s_i | p_j>
    B[1:, 0] = -l * f['ps']         # <p_i | s_j>
    B[1:, 1:] = np.outer(l, l) * (f['pps'] - f['ppp']) + np.eye(3) * f['ppp']
    return B[:li, :lj]

def build(pos, kinds, params, K=1.75, rcut=1e9):
    """kinds: list of element names; params[el] = dict(norb, es, ep, zeta, amp)
    radial overlaps: simple exponentials  amp_i*amp_j*exp(-r/lam_ij). Returns H, S, blocks."""
    norbs = [params[k]['norb'] for k in kinds]
    bl = blocks_of(norbs); N = sum(norbs)
    S = np.eye(N); H = np.zeros((N, N))
    eps = []
    for k in kinds:
        p = params[k]; eps += [p['es']] + ([p['ep']] * 3 if p['norb'] == 4 else [])
    eps = np.array(eps); H[np.diag_indices(N)] = eps
    for i in range(len(kinds)):
        for j in range(i + 1, len(kinds)):
            d = pos[j] - pos[i]; r = np.linalg.norm(d)
            if r > rcut: continue
            pi, pj = params[kinds[i]], params[kinds[j]]
            lam = 0.5 * (pi['lam'] + pj['lam'])
            g = np.exp(-r / lam)
            f = dict(ss=pi['as'] * pj['as'] * g, sp=pi['as'] * pj.get('ap', 0) * g,
                     ps=pi.get('ap', 0) * pj['as'] * g,
                     pps=-pi.get('ap', 0) * pj.get('ap', 0) * g,
                     ppp=0.4 * pi.get('ap', 0) * pj.get('ap', 0) * g)
            B = sk_block(norbs[i], norbs[j], d, f)
            S[np.ix_(bl[i], bl[j])] = B; S[np.ix_(bl[j], bl[i])] = B.T
    E = 0.5 * (eps[:, None] + eps[None, :])
    H = K * E * S; H[np.diag_indices(N)] = eps
    return H, S, bl

# ---------- exact ----------
def exact_grand(H, S, mu):
    w = eigh(H - mu * S, S, eigvals_only=True)
    return w[w < 0].sum()

def exact_levels(H, S):
    return eigh(H, S, eigvals_only=True)

# ---------- orthogonalisations (X = L K L, K = H - mu S) ----------
def lowdin_exact(S):
    return mfun(S, lambda w: w ** -0.5)

def lowdin_series(S, bl, order=2):
    Sg = S - np.eye(len(S))
    L = np.eye(len(S)) - 0.5 * Sg
    if order >= 2: L = L + 0.375 * Sg @ Sg
    if order >= 3: L = L - (5 / 16) * Sg @ Sg @ Sg
    return L

def pinch(M, bl):
    P = np.zeros_like(M)
    for b in bl: P[np.ix_(b, b)] = M[np.ix_(b, b)]
    return P

def lowdin_pinched(S, bl, tri=False):
    """resummed local Loewdin: S^-1/2 = a(Sg^2) + Sg b(Sg^2) with Sg^2 -> pinch(Sg^2).
    Exact when Sg^2 is block diagonal (dimers, bipartite path-cancelling).  tri=True adds
    the leading triangle terms 3/8 offdiag(Sg^2) - 5/16 [Sg^3 - Sg pinch(Sg^2) sym]."""
    N = len(S); Sg = S - np.eye(N); Q = pinch(Sg @ Sg, bl)
    A = np.zeros((N, N)); B = np.zeros((N, N))
    for b in bl:
        w, v = np.linalg.eigh(Q[np.ix_(b, b)]); x = np.sqrt(w.clip(1e-300))
        a = 0.5 * ((1 + x) ** -0.5 + (1 - x) ** -0.5)
        bb = np.where(x > 1e-8, ((1 + x) ** -0.5 - (1 - x) ** -0.5) / (2 * np.maximum(x, 1e-8)), -0.5)
        A[np.ix_(b, b)] = (v * a) @ v.T; B[np.ix_(b, b)] = (v * bb) @ v.T
    L = A + 0.5 * (Sg @ B + B @ Sg)
    if tri:
        S2 = Sg @ Sg
        L = L + 0.375 * (S2 - Q) - (5 / 16) * (S2 @ Sg - 0.5 * (Q @ Sg + Sg @ Q))
    return L

# ---------- local functionals on an orthogonal X (grand potential, per spin) ----------
def E_exact_orth(X):
    w = np.linalg.eigvalsh(X); return w[w < 0].sum()

def E_pinch(X, bl):
    X2 = X @ X
    return 0.5 * np.trace(X) - 0.5 * sum(np.trace(msqrt(X2[np.ix_(b, b)])) for b in bl)

def neighbours(X, bl, i, tol=1e-12):
    return [j for j in range(len(bl)) if j != i and np.abs(X[np.ix_(bl[i], bl[j])]).max() > tol]

def E_hub(X, bl, leafleaf=False):
    """star-cluster functional: E_i = Tr_hub min(X_star,0); leaves decoupled unless leafleaf."""
    E = 0.0
    for i, b in enumerate(bl):
        nb = neighbours(X, bl, i)
        idx = list(b) + [k for j in nb for k in bl[j]]
        Xc = X[np.ix_(idx, idx)].copy()
        if not leafleaf:
            off = len(b)
            for j in nb:
                n = len(bl[j])
                keep = Xc[off:off + n, off:off + n].copy()
                Xc[off:off + n, len(b):] = 0; Xc[len(b):, off:off + n] = 0
                Xc[off:off + n, off:off + n] = keep; off += n
        w, v = np.linalg.eigh(Xc)
        E += ((v[:len(b), :] ** 2).sum(0) * np.minimum(w, 0)).sum()
    return E

def E_signed(X, bl, t=1.0):
    """gauge-fixed signed pinch (rigorous lower bound for any 0<=t).  Same-sign inter-atomic
    hoppings (filled-filled, empty-empty; sign from on-site block) are moved, with weight t,
    into semidefinite pair pieces whose nuclear norm is a plain trace."""
    N = len(X); Pm = np.zeros((N, N)); Pp = np.zeros((N, N))
    for b in bl:
        w, v = np.linalg.eigh(X[np.ix_(b, b)])
        Pm[np.ix_(b, b)] = (v * (w < 0)) @ v.T; Pp[np.ix_(b, b)] = (v * (w >= 0)) @ v.T
    Xoff = X - pinch(X, bl)
    if isinstance(t, str):   # closed-form per-pair gauge: t_ij = q/(1+q), q = (gap_i gap_j / |h_ij|^2)^2
        gap = [np.abs(np.linalg.eigvalsh(X[np.ix_(b, b)])).min() for b in bl]
        Tm = np.zeros((N, N))
        for i, bi in enumerate(bl):
            for j, bj in enumerate(bl):
                if i == j: continue
                hn = np.linalg.norm(Xoff[np.ix_(bi, bj)], 2)
                if hn < 1e-14: continue
                q = (gap[i] * gap[j] / max(hn, 1e-300) ** 2) ** 2
                Tm[np.ix_(bi, bj)] = q / (1 + q)
        t = Tm
    tot = 0.0; C = np.zeros((N, N))
    for P, sgn in ((Pm, -1.0), (Pp, 1.0)):
        Y = t * (P @ Xoff @ P); D = np.zeros((N, N))
        for i, bi in enumerate(bl):
            for j, bj in enumerate(bl):
                if i == j: continue
                h = Y[np.ix_(bi, bj)]
                if np.abs(h).max() < 1e-14: continue
                D[np.ix_(bi, bi)] += msqrt(h @ h.T)
        C += Y + sgn * D; tot += np.trace(D)
    R = X - C; R2 = R @ R
    tot += sum(np.trace(msqrt(R2[np.ix_(b, b)])) for b in bl)
    return 0.5 * np.trace(X) - 0.5 * tot

def E_fidelity(H, S, bl, mu):
    """non-orthogonal pinch: Omega >= 1/2 Tr S^-1 K - 1/2 sum_i F([S^-1]_ii,[K S^-1 K]_ii)."""
    K = H - mu * S; Si = np.linalg.inv(S); M = K @ Si @ K
    tot = 0.0
    for b in bl:
        a = msqrt(Si[np.ix_(b, b)]); tot += np.trace(msqrt(a @ M[np.ix_(b, b)] @ a))
    return 0.5 * np.trace(Si @ K) - 0.5 * tot

# ---------- pair-exact pinch (ppx) ----------
def E_ppx(X, bl, tol=1e-13):
    """E_i = 1/2 Tr D_i - 1/2 Tr sqrt(D_i^2 + sum_j W_ij),
    W_ij = ([|X_pair|]_ii)^2 - D_i^2  (pair X_pair = [[D_i,h],[h^T,D_j]]).
    Exact for every dimer (any filling); equals the plain pinch when D_i = D_j = 0 or D_j = -D_i (scalar)."""
    E = 0.5 * np.trace(X)
    for i, bi in enumerate(bl):
        Di = X[np.ix_(bi, bi)]; M = Di @ Di
        for j, bj in enumerate(bl):
            if j == i: continue
            h = X[np.ix_(bi, bj)]
            if np.abs(h).max() < tol: continue
            idx = list(bi) + list(bj); A = mabs(X[np.ix_(idx, idx)])[:len(bi), :len(bi)]
            M = M + A @ A - Di @ Di
        E -= 0.5 * np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).clip(0)).sum()
    return E

def orth_pair_additive(K, S, bl, tri=False):
    """X built from exact pair Loewdin transforms: D~_i = D_i + sum_j ([X2_ij]_ii - D_i), X_ij = [X2_ij]_ij.
    tri=True adds every three-centre term of the Loewdin series through third order."""
    N = len(S); X = pinch(K, bl).copy()
    def ser3(Kc, Sc):
        n = len(Sc); Sg = Sc - np.eye(n); L = np.eye(n) - .5 * Sg + .375 * Sg @ Sg - (5 / 16) * Sg @ Sg @ Sg
        Kd = np.diag(np.diag(Kc))  # order bookkeeping is not needed: we subtract the same series for pairs
        return L @ Kc @ L
    X3pairs = pinch(K, bl).copy()
    for i, bi in enumerate(bl):
        for j, bj in enumerate(bl):
            if j <= i: continue
            idx = list(bi) + list(bj); ix = np.ix_(idx, idx)
            if np.abs(S[np.ix_(bi, bj)]).max() < 1e-14 and np.abs(K[np.ix_(bi, bj)]).max() < 1e-14: continue
            L2 = lowdin_exact(S[ix]); X2 = L2 @ K[ix] @ L2; D0 = pinch(K, bl)[ix]
            X[ix] += X2 - D0
            if tri: X3pairs[ix] += ser3(K[ix], S[ix]) - D0
    if tri: X = X + ser3(K, S) - X3pairs
    return (X + X.T) / 2

def E_ppx2(X, bl, tol=1e-13):
    """as E_ppx, but neighbour j is dressed by its own other neighbours (two-level cavity / chain i - j - {k}):
    W_ij = ([|X_c|]_ii)^2 - D_i^2,  X_c = cluster {i, j, N(j) minus i} with only i-j and j-k couplings kept."""
    E = 0.5 * np.trace(X); na = len(bl)
    for i, bi in enumerate(bl):
        Di = X[np.ix_(bi, bi)]; M = Di @ Di
        for j in neighbours(X, bl, i, tol):
            ks = [k for k in neighbours(X, bl, j, tol) if k != i]
            idx = list(bi) + list(bl[j]) + [q for k in ks for q in bl[k]]
            Xc = np.zeros((len(idx), len(idx))); pos = {}; o = 0
            for a in [i, j] + ks: pos[a] = list(range(o, o + len(bl[a]))); o += len(bl[a])
            for a in [i, j] + ks: Xc[np.ix_(pos[a], pos[a])] = X[np.ix_(bl[a], bl[a])]
            for a in [i] + ks:
                Xc[np.ix_(pos[a], pos[j])] = X[np.ix_(bl[a], bl[j])]; Xc[np.ix_(pos[j], pos[a])] = X[np.ix_(bl[j], bl[a])]
            A = mabs(Xc)[:len(bi), :len(bi)]
            M = M + A @ A - Di @ Di
        E -= 0.5 * np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).clip(0)).sum()
    return E

def E_inc(X, bl, order=2):
    """incremental expansion of the squared local absolute value:
    M_i = D_i^2 + sum_j d_j + sum_{j<k} d_jk (+...),  A(S) = ([|X restricted to i+S|]_ii)^2,
    d_j = A(j) - D_i^2, d_jk = A(jk) - A(j) - A(k) + D_i^2 ;  E_i = 1/2 Tr D_i - 1/2 Tr sqrt(M_i).
    order=1 is E_ppx.  Exact for clusters of <= order+1 atoms."""
    import itertools
    E = 0.5 * np.trace(X); na = len(bl)
    for i, bi in enumerate(bl):
        n = len(bi); Di = X[np.ix_(bi, bi)]; A0 = Di @ Di
        def A(Sset):
            idx = list(bi) + [q for a in Sset for q in bl[a]]
            a = mabs(X[np.ix_(idx, idx)])[:n, :n]; return a @ a
        others = [j for j in range(na) if j != i]
        A1 = {j: A([j]) for j in others}
        M = A0 + sum(A1[j] - A0 for j in others)
        if order >= 2:
            for j, k in itertools.combinations(others, 2):
                M = M + A([j, k]) - A1[j] - A1[k] + A0
        E -= 0.5 * np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).clip(0)).sum()
    return E
