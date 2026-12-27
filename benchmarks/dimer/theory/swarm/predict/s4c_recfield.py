"""4c. receptive field with a flexible regressor: butadiene (planar s-trans + thermal jitter), every block of Lam_opt predicted by
kernel ridge regression (cubic polynomial kernel) from the Cartesians of the atoms within k bonds of the block. k = 1, 2, 3, all.
Separates the irreducible locality error from the learning error. Ridge picked on a validation split."""
import numpy as np, sys, time
from plib import *
from s3_local import gdist
rng = np.random.default_rng(6)
TAU = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-2; SIG = 0.05; NTR, NVA, NTE = 1000, 150, 250
g0 = butadiene(180.0); nat = len(g0[0]); t0 = time.time(); X = []; Q = []
while len(Q) < NTR + NVA + NTE:
    x = g0[1] + SIG * rng.standard_normal(g0[1].shape)
    try: Q.append(Sys(g0[0], x, g0[2], tau=TAU)); X.append(x - g0[1])
    except AssertionError: pass
X = np.array(X); q0 = Q[0]; print('gauge tau %.0e, butadiene sigma %.2f A, %d train / %d val / %d test, built in %.0fs' % (TAU, SIG, NTR, NVA, NTE, time.time() - t0))
units = [(i, i) for i in range(nat)] + [tuple(b) for b in g0[2]]
def krr_fit(Xa, Y, ridge):
    c = 4 * Xa.shape[1] * SIG**2; K = (1 + Xa[:NTR] @ Xa[:NTR].T / c)**3; al = np.linalg.solve(K + ridge * np.trace(K) / NTR * np.eye(NTR), Y[:NTR] - Y[:NTR].mean(0))
    return (1 + Xa[NTR:] @ Xa[:NTR].T / c)**3 @ al + Y[:NTR].mean(0)
def looseness(Ls, idxs):
    out = []; npd = 0
    for L, t in zip(Ls, idxs):
        e = Q[t].Eof(L)
        if np.isfinite(e): out.append((Q[t].E - e) * KCAL)
        else: npd += 1
    return np.array(out), npd
for k in (0, 1, 2, 3, 99):
    pred = np.zeros((NVA + NTE, q0.n, q0.n)); natoms = []
    for (i, j) in units:
        d = gdist(nat, g0[2], [i, j]); sel = np.where(d <= k)[0]; natoms.append(len(sel)); Xa = X[:, sel, :].reshape(len(X), -1)
        Y = np.array([q.blk(q.Lam, i, j).ravel() for q in Q]); best = None
        for ridge in (1e-3, 1e-5, 1e-7):
            P = krr_fit(Xa, Y, ridge); err = ((P[:NVA] - Y[NTR:NTR + NVA])**2).sum()
            if best is None or err < best[0]: best = (err, P)
        P = best[1].reshape(NVA + NTE, len(q0.blocks[i]), len(q0.blocks[j]))
        pred[:, q0.blocks[i][0]:q0.blocks[i][-1] + 1, q0.blocks[j][0]:q0.blocks[j][-1] + 1] = P
        if i != j: pred[:, q0.blocks[j][0]:q0.blocks[j][-1] + 1, q0.blocks[i][0]:q0.blocks[i][-1] + 1] = P.transpose(0, 2, 1)
    pred = 0.5 * (pred + pred.transpose(0, 2, 1)); te = range(NTR + NVA, NTR + NVA + NTE); Ls = pred[NVA:]
    rel = np.mean([np.linalg.norm(L - Q[t].Lam) / np.linalg.norm(Q[t].Lam) for L, t in zip(Ls, te)]); lo, npd = looseness(Ls, te)
    lo1, _ = looseness([newton(Q[t].X, L, Q[t].idx, TAU, tol=0.0, maxit=1)[0] if np.linalg.eigvalsh(L)[0] > 1e-6 else L for L, t in zip(Ls, te)], te)
    print('  receptive field k=%s bonds (atoms seen per block: %d..%d of %d)  rel dLam %5.2f%%  looseness mean %7.3f std %6.3f max %7.3f kcal/mol  notPD %d/%d | after 1 Newton step: mean %6.3f std %6.3f'
          % ('all' if k == 99 else k, min(natoms), max(natoms), nat, 100 * rel, lo.mean(), lo.std(), lo.max(), npd, NTE, lo1.mean(), lo1.std())); sys.stdout.flush()
lo = np.array([(Q[t].E - Q[t].Eof(lam_atom0(Q[t].X, Q[t].blocks))) * KCAL for t in range(NTR + NVA, NTR + NVA + NTE)])
Lm = np.mean([q.Lam for q in Q[:NTR]], 0); lc = np.array([(Q[t].E - Q[t].Eof(Lm)) * KCAL for t in range(NTR + NVA, NTR + NVA + NTE)])
print('  reference: closed-form atom-level Lam: mean %.2f std %.2f ; constant mean Lam: mean %.2f std %.2f ; exact-energy std over the ensemble %.2f kcal/mol' % (lo.mean(), lo.std(), lc.mean(), lc.std(), np.std([Q[t].Eex for t in range(NTR + NVA, NTR + NVA + NTE)]) * KCAL))
print('total %.0fs' % (time.time() - t0))
