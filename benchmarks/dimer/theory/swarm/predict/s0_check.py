"""sanity: bond-pattern optimum vs exact as a function of the log-det gauge parameter tau; Hessian spectrum; fd checks."""
import numpy as np, time, sys
from plib import *
mols = (('ethylene', ethylene), ('butadiene', butadiene), ('propene', propene), ('formaldehyde', formaldehyde), ('methanol', methanol),
        ('polyene8', lambda: polyene(8)), ('alkane6', lambda: alkane(6)))
for mu in (-9.0, -9.3):
  print('=== mu = %.1f' % mu)
  for name, f in mols:
    for tau in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        t = time.time(); s = Sys(*f(), tau=tau, mu=mu); w = np.linalg.eigvalsh(s.H); no = s.ne // 2; he = np.linalg.eigvalsh(s.Hs)
        if tau == 1e-1:
            sa = Sys(*f(), pair=False, tau=1e-5, mu=mu)
            print('%-12s n=%2d npar=%3d HOMO %.3f LUMO %.3f Eex %.4f  E_atom-Eex %.4f eV (nit %d, gmax %.0e)' % (name, s.n, len(s.idx), w[no - 1], w[no], s.Eex, sa.E - s.Eex, sa.nit, sa.gmax)); L3 = s.Lam
        le = np.linalg.eigvalsh(s.Lam)
        print('   tau %.0e  E_bond-Eex %+.6f eV  nit %3d gmax %.0e  lam_min %.4f cond(Lam) %.1e |Lam|_F %.2f  hess eig min %.1e max %.1e cond %.1e  %.2fs'
              % (tau, s.E - s.Eex, s.nit, s.gmax, le[0], le[-1] / le[0], np.linalg.norm(s.Lam), he[0], he[-1], he[-1] / he[0], time.time() - t)); sys.stdout.flush()
print('ethylene twist, per spin eV rel. planar (torsion report: exact .1535 .5962; bond* .1535 .5962; star* .1777 .6637)')
r = None
for phi in (0, 30, 60, 75, 80):
    try: s = Sys(*ethylene(phi)); sa = Sys(*ethylene(phi), pair=False, tau=1e-5)
    except AssertionError as e: print(phi, e); continue
    v = np.array([s.Eex, s.E, sa.E]) / 2
    if r is None: r = v
    print(phi, (v - r).round(4), 'gap/2', round(s.gap, 3), 'nit', s.nit, 'abs err bond (eV, both spins) %.5f' % (s.E - s.Eex))
s = Sys(*ethylene(30)); rng = np.random.default_rng(0); d = rng.standard_normal(len(s.idx)) * 0.1
L1 = s.Lam + to_mat(d, s.idx, s.n); F, g, Hs, G = grad_hess(s.X, L1, s.idx, tau=1e-2); h = 1e-5; e = rng.standard_normal(len(d))
Fp, gp, _, _ = grad_hess(s.X, L1 + to_mat(h * e, s.idx, s.n), s.idx, False, tau=1e-2); Fm, gm, _, _ = grad_hess(s.X, L1 - to_mat(h * e, s.idx, s.n), s.idx, False, tau=1e-2)
print('fd grad', (Fp - Fm) / (2 * h), g @ e, ' fd hess err', np.abs((gp - gm) / (2 * h) - Hs @ e).max())
