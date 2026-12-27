"""Hybrid: star-level optimum (atom-block Lam, local solve) + ONE second-order step in the off-diagonal blocks of Lam.
 'quad'  = quadratic-model estimate G0 - 1/2 g^T Hess^-1 g (not a bound)
 'diagH' = same with diagonal Hessian (independent elements; local closed form; not a bound)
 'G(L+d)' = exact G at the stepped Lam (rigorous bound, but needs the Lyapunov solve with non-block-diagonal Lam)
Pattern r1 = bonded atom pairs, r2 = pairs within two hops.  Fixed mu = exact mid-gap.  eV per spin relative to planar."""
import sys, numpy as np
from lib import *
from t4_c4h6 import c4h6
from t5_closed import hopdist, expand
def step(X, at, Lam0, P):
    n = len(X); iu = [(i, j) for i in range(n) for j in range(i + 1, n) if P[i, j]]
    def grad(L):
        U = G_of_Lam(X, L)[1]; W = -(U @ U); return np.array([W[i, j] for i, j in iu])
    g0 = grad(Lam0); Hs = np.zeros((len(iu), len(iu))); h = 1e-5
    for k, (i, j) in enumerate(iu):
        L = Lam0.copy(); L[i, j] += h; L[j, i] += h; Hs[:, k] = (grad(L) - g0) / h
    Hs = 0.5 * (Hs + Hs.T); d = -np.linalg.solve(Hs, g0); L = Lam0.copy()
    for k, (i, j) in enumerate(iu): L[i, j] += d[k]; L[j, i] += d[k]
    G0 = G_of_Lam(X, Lam0)[0]
    return G0 + 0.5 * g0 @ d, G0 - 0.5 * (g0**2 / np.diag(Hs)).sum(), (G_of_Lam(X, L)[0] if np.linalg.eigvalsh(L)[0] > 0 else np.nan)
def run(name, make, N, angles):
    print(name); ref = None; cols = ["exact", "star*", "quad r1", "diagH r1", "G(L+d) r1", "quad r2", "diagH r2", "G(L+d) r2"]
    print("phi  " + " ".join("%10s" % c for c in cols))
    for phi in angles:
        H, at = make(phi)[:2]; n = len(H); w = np.linalg.eigvalsh(H); mu = 0.5 * (w[N - 1] + w[N]); X = H - mu * np.eye(n)
        om = lambda t: 0.5 * np.trace(X) - 0.5 * t + mu * N
        g, U, Lam, _ = share_min(X, at); D = hopdist(H, at); row = [w[:N].sum(), om(g)]
        for r in (1, 2): row += [om(v) for v in step(X, at, Lam, expand(D, at, n, r) & ~expand(D, at, n, 0))]
        if ref is None: ref = row; print("abs  " + " ".join("%10.4f" % v for v in row))
        print("%4.0f " % phi + " ".join("%+10.4f" % (v - r) for v, r in zip(row, ref))); sys.stdout.flush()
run("toy ethylene", ethylene, 6, (0.0, 30, 60, 85))
run("toy C4H6, central twist", c4h6, 11, (0.0, 30, 60, 90))
