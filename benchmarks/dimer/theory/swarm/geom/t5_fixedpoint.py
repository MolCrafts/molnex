"""how many 'scaling' iterations Lam_i <- 2 sqrt(Lam_i (P^2)_ii Lam_i) are needed?"""
import numpy as np
from lib import *
from spmodel import *
from geomlib import united
def report(name, H, bl, mu):
    Eref = l1_solve(H, bl, mu)[0]; Ex = exact_gc(H, mu)
    for damp in (1.0, 0.5):
        hist = []; l1_solve(H, bl, mu, method='fp', maxit=200, damp=damp, hist=hist, tol=1e-12)
        errs = [abs(hist[k][0]-Eref) for k in (0, 1, 2, 4, 8, 16, 32) if k < len(hist)]
        print('  %-28s damp=%.1f |E_k - E_LM| at k=0,1,2,4,8,16,32: %s   (E_LM-E_exact=%.4f)' % (name, damp, ' '.join('%.1e' % e for e in errs), Eref-Ex))
ring = lambda n: [(i, (i+1) % n) for i in range(n)]; chain = lambda n: [(i, i+1) for i in range(n-1)]
report('benzene', huckel(6, ring(6)), [[i] for i in range(6)], 0.0)
report('hexatriene', huckel(6, chain(6)), [[i] for i in range(6)], 0.0)
report('naphthalene', huckel(10, [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(4,6),(6,7),(7,8),(8,9),(9,5)]), [[i] for i in range(10)], 0.0)
report('hetero chain mu=-0.1', huckel(6, chain(6), eps=[-1., 0, 0, 0, 0, .5]), [[i] for i in range(6)], -0.1)
sp, xyz, bonds = ethylene(30.0); H, bl = build(sp, xyz, bonds)
report('ethylene sp atom blocks', H, bl, -10.5); report('ethylene sp united blocks', H, united(sp, bonds, bl), -10.5)
