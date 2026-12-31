"""Variational electrostatic coupling in potential space.
E_tot = min_rho 2<H0,rho> + C(q),  C(q) = 1/2 q J q + F x.q,  q = Z - n,  sum q = 0
      = max_v [ E_gc(H0 + diag(v); mu=0) - v.Z - 1/2 (w - c 1)^T J^{-1} (w - c 1) ],  w = v + F x   (concave in v, unique)
"""
import numpy as np
from scipy.optimize import minimize
from lib import *
def solve(H0, bl, J, Z, x, F, egc):
    n = len(bl); Ji = np.linalg.inv(J); one = np.ones(n)
    def negD(v):
        H = H0.copy()
        for b, vi in zip(bl, v): H[b, b] += vi
        w = v + F*x; c = (one @ Ji @ w)/(one @ Ji @ one); u = w - c
        return -(egc(H) - v @ Z - 0.5*u @ Ji @ u)
    r = minimize(negD, np.zeros(n), method='BFGS', options=dict(gtol=1e-7))
    r = minimize(negD, r.x, method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-13, maxiter=20000))
    w = r.x + F*x; c = (one @ Ji @ w)/(one @ Ji @ one); q = -Ji @ (w - c)
    return -r.fun, q
def run(name, n, eps, betas, U=1.2):
    H0 = huckel(n, [(i, i+1, -b) for i, b in enumerate(betas)], eps=eps); bl = [[i] for i in range(n)]
    x = np.arange(n)*1.0 - (n-1)/2
    J = 1/np.sqrt((x[:, None]-x[None, :])**2*0.5 + 1/U**2); Z = np.ones(n)
    print('--', name)
    for lab, egc in (('exact', lambda H: exact_gc(H, 0.0)), ('LM-1', lambda H: l1_solve(H, bl, 0.0)[0])):
        r = {F: solve(H0, bl, J, Z, x, F, egc) for F in (-0.05, 0.0, 0.05)}
        dip = {F: x @ r[F][1] for F in r}
        print('  %-6s E=%.5f  q=%s  dipole=%.4f  alpha=-d(dip)/dF=%.4f  -d2E/dF2=%.4f' % (lab, r[0.0][0], np.round(r[0.0][1], 4), dip[0.0],
              -(dip[0.05]-dip[-0.05])/0.1, -(r[0.05][0]-2*r[0.0][0]+r[-0.05][0])/0.05**2))
run('polar dimer (eps=-1,0)', 2, [-1.0, 0.0], [1.0])
run('acrolein-like chain O=C-C=C (eps_O=-1)', 4, [-1.0, 0, 0, 0], [1.0, 0.8, 1.0])
run('hexatriene, donor/acceptor ends', 6, [-1.0, 0, 0, 0, 0, 0.5], [1.0, .8, 1., .8, 1.])
run('benzene-like ring? (chain 6 uniform)', 6, [0.]*6, [1.0, .8, 1., .8, 1.])
