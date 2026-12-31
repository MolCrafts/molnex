"""4b. best case for predictability: ONE molecule (ethylene), full geometric information (all 18 Cartesians, fixed frame),
flexible smooth regressors (polynomial / Gaussian kernel ridge, numpy). Learning curves of Lam error and energy looseness.
This removes the locality and the feature-basis limitations of s4: what remains is the intrinsic smoothness of geometry -> Lam_opt."""
import numpy as np, sys, time
from plib import *
rng = np.random.default_rng(5)
TAU = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-2
def dataset(n, sig, twist):
    X = []; Q = []
    while len(Q) < n:
        g = ethylene(rng.uniform(0, 60) if twist else 0.0); x = g[1] + sig * rng.standard_normal(g[1].shape)
        try: q = Sys(g[0], x, g[2], tau=TAU)
        except AssertionError: continue
        Q.append(q); X.append((x - ethylene(0.0)[1]).ravel())
    return np.array(X), Q
def krr(Xtr, Ytr, Xte, kind, par, ridge):
    if kind == 'poly': K = lambda a, b: (1 + a @ b.T / par[0])**par[1]
    else: K = lambda a, b: np.exp(-((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T) / (2 * par[0]**2))
    Ktr = K(Xtr, Xtr); al = np.linalg.solve(Ktr + ridge * np.trace(Ktr) / len(Ktr) * np.eye(len(Ktr)), Ytr); return K(Xte, Xtr) @ al
def score(P, Qte):
    rel = []; loose = []; npd = 0
    for p, q in zip(P, Qte):
        L = to_mat(p, q.idx, q.n); rel.append(np.linalg.norm(L - q.Lam) / np.linalg.norm(q.Lam)); e = q.Eof(L)
        if np.isfinite(e): loose.append((q.E - e) * KCAL)
        else: npd += 1
    return 100 * np.mean(rel), np.mean(loose), np.std(loose), np.max(loose), npd
print('gauge tau = %.0e' % TAU)
for sig, twist in ((0.02, False), (0.05, False), (0.05, True)):
    t0 = time.time(); X, Q = dataset(2300, sig, twist); Y = np.array([q.Lam[q.idx[:, 0], q.idx[:, 1]] for q in Q]); Xte, Qte = X[2000:], Q[2000:]
    mu_y = Y[:2000].mean(0); P = np.tile(mu_y, (300, 1)); r = score(P, Qte)
    print('\nethylene, jitter sigma %.2f A%s  (%.0fs). 300 test geometries. looseness = E(Lam_opt)-E(Lam_pred), kcal/mol' % (sig, ', random twist 0..60 deg' if twist else ', planar reference', time.time() - t0))
    print('   %-34s N=%4d  rel dLam %6.2f%%  looseness mean %7.3f std %7.3f max %8.3f  notPD %d' % ('constant (mean Lam)', 2000, *r))
    for kind, pars in (('poly', [(18 * sig**2 * 4, 1), (18 * sig**2 * 4, 2), (18 * sig**2 * 4, 3), (18 * sig**2 * 4, 4)]), ('gauss', [(l,) for l in (0.15, 0.3, 0.6)] if not twist else [(l,) for l in (0.3, 0.6, 1.2)])):
        for par in pars:
            for N in (100, 300, 1000, 2000):
                best = None
                for ridge in (1e-3, 1e-5, 1e-7, 1e-9):
                    r = score(krr(X[:N], Y[:N] - mu_y, Xte, kind, par, ridge) + mu_y, Qte)
                    if best is None or (r[4], r[1]) < (best[4], best[1]): best = r + (ridge,)
                print('   %-34s N=%4d  rel dLam %6.2f%%  looseness mean %7.3f std %7.3f max %8.3f  notPD %d  (ridge %.0e)' % ('%s %s' % (kind, 'degree %d' % par[1] if kind == 'poly' else 'length %.2f A' % par[0]), N, *best))
    sys.stdout.flush()
