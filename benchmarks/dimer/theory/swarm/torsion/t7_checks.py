"""(1) random bound checks; (2) why merging gives the wrong sign; (3) iteration counts for the convex solve."""
import numpy as np
from lib import *
from scipy.optimize import minimize
rng = np.random.default_rng(0); wG = wS = wK = wB = 1e9; kord = 1e9
for t in range(300):
    n = 9; H = rng.normal(size=(n, n)); H = H + H.T; ex = np.abs(np.linalg.eigvalsh(H)).sum(); bl = [[0, 1, 2], [3, 4], [5], [6, 7, 8]]
    A = rng.normal(size=(n, n)); Lam = A @ A.T + 0.1 * np.eye(n); wG = min(wG, G_of_Lam(H, Lam)[0] - ex)
    k2 = krylov2(H, bl); wK = min(wK, k2 - ex); kord = min(kord, atom_level(H, bl) - k2)
    U = rng.normal(size=(n, n)); U = (U + U.T) * 0.2; E = H - 0.5 * (Lam @ U + U @ Lam)
    wB = min(wB, 0.5 * np.trace(Lam) + 0.5 * np.trace(Lam @ U @ U) + sum(np.linalg.svd(E[b, :], compute_uv=False).sum() for b in bl) - ex)
    if t < 60:
        s = share_min(H, bl)[0]; wS = min(wS, s - ex); assert s <= atom_level(H, bl) + 1e-8
print("1 min(bound - Tr|X|) over random H: G(random Lam) %.2e | star* %.2e | Krylov2 %.2e (atom-Kry2 >= %.2e) | B(random Lam,U) %.2e" % (wG, wS, wK, kord, wB))
A = rng.normal(size=(9, 9)); A = A + A.T; print("  G(|X|) - Tr|X| = %.2e" % (G_of_Lam(A, psqrt(A @ A))[0] - np.abs(np.linalg.eigvalsh(A)).sum()))
print("2 merged C=C block, fixed mu=-9.0 (mid-gap): Tr sqrt(M_BB) and discarded weight ||M_B,H||_F^2 ; atom partition discarded ||M_offdiag||_F^2/2")
for phi in (0.0, 30, 60, 90):
    H, at = ethylene(phi); X = H - (-9.0) * np.eye(12); M = X @ X; B = list(range(8)); Hh = list(range(8, 12))
    off_atom = 0.5 * (np.linalg.norm(M)**2 - sum(np.linalg.norm(M[np.ix_(b, b)])**2 for b in at))
    print("  phi=%2.0f  Tr|X| %.4f  merged Tr sqrt(M_BB)+H %.4f  ||M_BH||^2 %.2f  ||M_C1C2||^2 %.2f | atom: sum Tr sqrt %.4f discarded %.2f" % (
        phi, np.abs(np.linalg.eigvalsh(X)).sum(), atom_level(X, [B] + [[h] for h in Hh]), np.linalg.norm(M[np.ix_(B, Hh)])**2, np.linalg.norm(M[:4, 4:8])**2, atom_level(X, at), off_atom))
print("3 L-BFGS iterations to converge the convex problem (toy ethylene 60 deg, mu=-9): gap to converged value after k iterations")
H, at = ethylene(60.0); X = H + 9.0 * np.eye(12); ex = np.abs(np.linalg.eigvalsh(X)).sum()
bo = [list(range(8)), [0, 1, 2, 3, 8], [0, 1, 2, 3, 9], [4, 5, 6, 7, 10], [4, 5, 6, 7, 11]]
for nm, cl in (("star", at), ("bond", bo)):
    n = 12; M = X @ X; sizes = [len(c) for c in cl]; hist = []
    def build(x):
        Lam = np.zeros((n, n)); Cs = []; p = 0
        for c, s in zip(cl, sizes):
            C = x[p:p + s * s].reshape(s, s); p += s * s; Cs.append(C); Lam[np.ix_(c, c)] += C @ C.T
        return Lam, Cs
    def f(x):
        Lam, Cs = build(x); g, U = G_of_Lam(X, Lam); W = np.eye(n) - U @ U
        return g, np.concatenate([(W[np.ix_(c, c)] @ C).ravel() for c, C in zip(cl, Cs)])
    cover = np.zeros(n)
    for c in cl: cover[c] += 1
    x0 = np.concatenate([psqrt(psqrt(M[np.ix_(c, c)]) / np.sqrt(np.outer(cover[c], cover[c]))).ravel() for c in cl])
    r = minimize(f, x0, jac=True, method="L-BFGS-B", callback=lambda x: hist.append(f(x)[0]), options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-9})
    print("  %s: exact %.5f start %.5f final %.5f nit %d; half-energy error (eV) after k=1,2,5,10,20,50,100: %s" % (nm, ex, f(x0)[0], r.fun, r.nit, " ".join("%.4f" % (0.5 * (hist[min(k, len(hist)) - 1] - r.fun)) for k in (1, 2, 5, 10, 20, 50, 100))))
