"""ring systems (toy sp, ring term on): error of relative energies vs number of sweeps T (sqrt closure), eV"""
import numpy as np
from bzlib import *
from models import *
def run(title, geoms, labs, nel, ring, Ts=(0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)):
    print('\n== %s: error of dE (eV) rel. to first geometry; last column abs. error at first geometry ==' % title)
    Hs = [build(*g, beta=2.0) for g in geoms]; ex = []; mus = []
    for H, bl in Hs:
        e, mu, w = exact_E(H, None, nel); ex.append(e); mus.append(mu)
    print('   exact dE: ' + ' '.join('%9.4f' % (e-ex[0]) for e in ex[1:]))
    print('   T    ' + ' '.join('%9s' % l for l in labs[1:]) + '   abs(first)')
    for T in Ts:
        v = [energy(H, None, bl, nel, mu, T=T, loops='cycles', cycles=ring, c=8.0, ny=120) for (H, bl), mu in zip(Hs, mus)]
        print('   %-4d ' % T + ' '.join('%+9.4f' % ((v[i]-v[0])-(ex[i]-ex[0])) for i in range(1, len(v))) + '   %+9.4f' % (v[0]-ex[0]))
run('C6H6', [ring_cnhn(6, [1.40]*6), ring_cnhn(6, [1.36, 1.44]*3), ring_cnhn(6, [1.32, 1.48]*3), ring_cnhn(6, [1.40]*6, pucker=0.15)], ['D6h', 'K.04', 'K.08', 'puck.15'], 30, [tuple(range(6))])
run('C4H4', [ring_cnhn(4, [1.40, 1.50]*2), ring_cnhn(4, [1.35, 1.55]*2), ring_cnhn(4, [1.45]*4, pucker=0.2)], ['r.05', 'r.10', 'sq.puck.2'], 20, [tuple(range(4))])
