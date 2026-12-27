"""Closed-form (non-iterated) choices of Lam on the atoms+bonds pattern, evaluated in the rigorous bound G(Lam);
then the fully local rigorous bound B(Lam,U) = 1/2 Tr Lam + 1/2 Tr(Lam U^2) + sum_i ||row_i(X - (Lam U + U Lam)/2)||_*
with U truncated to a finite range.  Fixed mu = exact mid-gap.  Energies per spin, eV, relative to planar."""
import sys, numpy as np
from lib import *
from t4_c4h6 import c4h6
def pattern(n, clusters):
    P = np.zeros((n, n), bool)
    for c in clusters: P[np.ix_(c, c)] = True
    return P
def lam_first(X, at, P):
    """L1: Lam_ii = sqrt(M_ii); off-diagonal blocks = first-order sqrt perturbation (Sylvester), kept on pattern P."""
    M = X @ X; n = len(X); L = np.zeros((n, n)); ev = [np.linalg.eigh(M[np.ix_(b, b)]) for b in at]
    for i, b in enumerate(at):
        L[np.ix_(b, b)] = (ev[i][1] * np.sqrt(ev[i][0].clip(0))) @ ev[i][1].T
        for k, c in enumerate(at):
            if k != i and P[b[0], c[0]]:
                C = ev[i][1].T @ M[np.ix_(b, c)] @ ev[k][1]
                C /= np.sqrt(ev[i][0].clip(1e-12))[:, None] + np.sqrt(ev[k][0].clip(1e-12))[None]
                L[np.ix_(b, c)] = ev[i][1] @ C @ ev[k][1].T
    return L
def lam_bond(X, at, bonds):
    """L2: average over the clusters containing each element of the exact sqrt of the cluster-pinched M."""
    M = X @ X; n = len(X); L = np.zeros((n, n)); cnt = np.zeros((n, n))
    for c in bonds: L[np.ix_(c, c)] += psqrt(M[np.ix_(c, c)]); cnt[np.ix_(c, c)] += 1
    return L / cnt.clip(1)
def B_local(X, L, U, at):
    E = X - 0.5 * (L @ U + U @ L)
    return 0.5 * np.trace(L) + 0.5 * np.trace(L @ U @ U) + sum(np.linalg.svd(E[b, :], compute_uv=False).sum() for b in at)
def hopdist(H, at):
    m = len(at); A = np.array([[np.abs(H[np.ix_(at[i], at[j])]).max() > 0 for j in range(m)] for i in range(m)]) | np.eye(m, dtype=bool)
    D = np.full((m, m), 99); R = np.eye(m, dtype=bool)
    for d in range(m):
        D[R & (D == 99)] = d; R = (R.astype(int) @ A.astype(int)) > 0
    return D
def expand(D, at, n, r):
    P = np.zeros((n, n), bool)
    for i in range(len(at)):
        for j in range(len(at)):
            if D[i, j] <= r: P[np.ix_(at[i], at[j])] = True
    return P
def run(name, make, N, angles):
    print(name); ref = None
    cols = ["exact", "atom", "G(L1)", "G(L2)", "bond*", "B(U r1)", "B(U r2)", "B(U r3)", "minEig L1/L2"]
    print("phi  " + " ".join("%9s" % c for c in cols))
    for phi in angles:
        H, at, bo = make(phi)[:3]; n = len(H); w = np.linalg.eigvalsh(H); mu = 0.5 * (w[N - 1] + w[N]); X = H - mu * np.eye(n)
        om = lambda t: 0.5 * np.trace(X) - 0.5 * t + mu * N
        P = pattern(n, bo); L1 = lam_first(X, at, P); L2 = lam_bond(X, at, bo)
        g, U, Lam, _ = share_min(X, bo); D = hopdist(H, at)
        row = [w[:N].sum(), om(atom_level(X, at)), om(G_of_Lam(X, L1)[0]), om(G_of_Lam(X, L2)[0]), om(g)] + [om(B_local(X, Lam, U * expand(D, at, n, r), at)) for r in (1, 2, 3)]
        if ref is None: ref = row; print("abs  " + " ".join("%9.4f" % v for v in row))
        print("%4.0f " % phi + " ".join("%+9.4f" % (v - r) for v, r in zip(row, ref)) + "   %.3f %.3f" % (np.linalg.eigvalsh(L1)[0], np.linalg.eigvalsh(L2)[0])); sys.stdout.flush()
if __name__ == "__main__":
    def eth(phi):
        H, at = ethylene(phi); return H, at, [list(range(8)), [0, 1, 2, 3, 8], [0, 1, 2, 3, 9], [4, 5, 6, 7, 10], [4, 5, 6, 7, 11]]
    run("toy ethylene", eth, 6, (0.0, 30, 60, 85))
    run("toy C4H6, central twist", c4h6, 11, (0.0, 30, 60, 90))
