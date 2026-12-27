"""Shared helpers: exact diagonalisation (Heisenberg, Hubbard) and matching ensembles."""
import numpy as np, itertools
from functools import lru_cache

# ---------- Heisenberg: H = sum K_ij (S_i.S_j - 1/4) = -sum K_ij P_singlet(ij) ----------
def heis(n, bonds):
    """bonds: list of (i,j,K). returns (E0 in lowest-|Sz| sector, singlet probs per bond)."""
    dim = 2**n
    H = np.zeros((dim, dim))
    for (i, j, K) in bonds:
        for s in range(dim):
            bi, bj = (s >> i) & 1, (s >> j) & 1
            if bi != bj:
                H[s, s] -= 0.5 * K
                H[s ^ (1 << i) ^ (1 << j), s] += 0.5 * K
    # restrict to Sz = 0 or 1/2
    idx = [s for s in range(dim) if bin(s).count('1') == n // 2]
    Hs = H[np.ix_(idx, idx)]
    w, v = np.linalg.eigh(Hs)
    g = v[:, 0]
    probs = []
    for (i, j, K) in bonds:
        Hb = np.zeros((dim, dim))
        for s in range(dim):
            bi, bj = (s >> i) & 1, (s >> j) & 1
            if bi != bj:
                Hb[s, s] += 0.5
                Hb[s ^ (1 << i) ^ (1 << j), s] -= 0.5
        probs.append(g @ Hb[np.ix_(idx, idx)] @ g)
    return w[0], np.array(probs), w

# ---------- Hubbard ED ----------
def hubbard(n, hop, U, eps=None, nup=None, ndn=None, return_vec=False):
    """hop: list of (i,j,t) meaning -t c+_i c_j + h.c. ; U scalar or array; eps site energies."""
    eps = np.zeros(n) if eps is None else np.asarray(eps, float)
    U = np.full(n, U, float) if np.isscalar(U) else np.asarray(U, float)
    if nup is None: nup = (n + 1) // 2
    if ndn is None: ndn = n // 2
    def sector(k):
        return [sum(1 << i for i in c) for c in itertools.combinations(range(n), k)]
    def hopmat(states):
        ix = {s: a for a, s in enumerate(states)}
        T = np.zeros((len(states), len(states)))
        for a, s in enumerate(states):
            for (i, j, t) in hop:
                for (p, q) in ((i, j), (j, i)):
                    if (s >> q) & 1 and not (s >> p) & 1:
                        s2 = s ^ (1 << q) ^ (1 << p)
                        lo, hi = min(p, q), max(p, q)
                        sgn = (-1) ** bin(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))).count('1')
                        T[ix[s2], a] += -t * sgn
        return T
    su, sd = sector(nup), sector(ndn)
    Tu, Td = hopmat(su), hopmat(sd)
    H = np.kron(Tu, np.eye(len(sd))) + np.kron(np.eye(len(su)), Td)
    occu = np.array([[(s >> i) & 1 for i in range(n)] for s in su], float)
    occd = np.array([[(s >> i) & 1 for i in range(n)] for s in sd], float)
    diag = np.zeros((len(su), len(sd)))
    for i in range(n):
        diag += U[i] * np.outer(occu[:, i], occd[:, i])
        diag += eps[i] * (occu[:, i][:, None] + occd[:, i][None, :])
    H += np.diag(diag.ravel())
    w, v = np.linalg.eigh(H)
    if not return_vec: return w[0]
    p = (v[:, 0] ** 2).reshape(len(su), len(sd))
    dens = np.array([(p.sum(1) * occu[:, i]).sum() + (p.sum(0) * occd[:, i]).sum() for i in range(n)])
    return w[0], dens

def hub_dimer(t, U):
    return U / 2 - np.sqrt(U * U / 4 + 4 * t * t)

# ---------- scalar monomer-dimer ensemble ----------
def matchZ(n, wts):
    """wts: dict {(i,j): w}. Z = sum over matchings prod w. returns Z."""
    nb = {i: [] for i in range(n)}
    for (i, j), w in wts.items():
        nb[i].append((j, w)); nb[j].append((i, w))
    @lru_cache(None)
    def Z(mask):
        if mask == 0: return 1.0
        v = (mask & -mask).bit_length() - 1
        rest = mask & ~(1 << v)
        z = Z(rest)
        for (u, w) in nb[v]:
            if (rest >> u) & 1:
                z += w * Z(rest & ~(1 << u))
        return z
    return Z((1 << n) - 1)

def match_logZ_grad(n, wts, h=1e-6):
    """ln Z and Pauling bond orders p_e = dlnZ/dln w_e (finite difference)."""
    l0 = np.log(matchZ(n, wts)); p = {}
    for e in wts:
        w2 = dict(wts); w2[e] = wts[e] * (1 + h)
        p[e] = (np.log(matchZ(n, w2)) - l0) / np.log1p(h)
    return l0, p

def bp_logZ(n, wts, depth):
    """Bethe (cavity) estimate of ln Z with `depth` synchronous sweeps; exact on trees for depth>=diameter."""
    nb = {i: {} for i in range(n)}
    for (i, j), w in wts.items():
        nb[i][j] = w; nb[j][i] = w
    m = {(i, j): 1.0 for i in nb for j in nb[i]}  # m[i->j]
    for _ in range(depth):
        m = {(i, j): 1.0 / (1.0 + sum(nb[i][k] * m[(k, i)] for k in nb[i] if k != j)) for (i, j) in m}
    lz = 0.0
    for i in nb:
        lz += np.log(1.0 + sum(nb[i][k] * m[(k, i)] for k in nb[i]))
    for (i, j), w in wts.items():
        lz -= np.log(1.0 + w * m[(i, j)] * m[(j, i)])
    return lz

def ring(n, w=1.0): return {(i, (i + 1) % n) if i < (i + 1) % n else ((i + 1) % n, i): w for i in range(n)}
def chain(n, w=1.0): return {(i, i + 1): w for i in range(n - 1)}
