"""identity checks: trees exact at fixed point; rings need holonomy; zeta exact; nonorthogonal versions"""
import numpy as np, sys
from bzlib import *
rng = np.random.default_rng(0)
def rand_model(dims, edges, nonorth=False, sc=1.0):
    bl = []; k = 0
    for d in dims: bl.append(list(range(k, k+d))); k += d
    H = np.zeros((k, k)); S = np.eye(k)
    for b in bl:
        a = rng.normal(size=(len(b),)*2); H[np.ix_(b, b)] = a+a.T
    for i, j in edges:
        B = sc*rng.normal(size=(dims[i], dims[j])); H[np.ix_(bl[i], bl[j])] = B; H[np.ix_(bl[j], bl[i])] = B.T
        if nonorth:
            B = 0.06*rng.normal(size=(dims[i], dims[j])); S[np.ix_(bl[i], bl[j])] = B; S[np.ix_(bl[j], bl[i])] = B.T
    return H, (S if nonorth else None), bl
tree = [(0,1),(1,2),(1,3),(3,4),(4,5),(3,6),(6,7)]; dims = [4,4,1,4,4,1,4,1]
ring6 = [(i,(i+1)%6) for i in range(6)]+[(0,6),(3,7)]
fused = [(0,1),(1,2),(2,3),(3,0),(2,4),(4,5),(5,3)]
K4 = [(i,j) for i in range(4) for j in range(i+1,4)]
print('system            orth  exact        tree(conv)   +cycles      +zeta        resid  nit   | T=0   T=1   T=2   T=3 (err of zeta/tree)')
for name, dm, ed in (('tree 8 atoms', dims, tree), ('ring6 + 2 leaves', [4,4,4,4,4,4,1,1], ring6), ('fused 4-4', [4,2,3,4,1,4], fused), ('K4 (complete)', [4,1,4,2], K4)):
    for no in (False, True):
        H, S, bl = rand_model(dm, ed, no); nel = 2*(len(H)//2)
        Ee, mu, w = exact_E(H, S, nel)
        o = {}
        Et = energy(H, S, bl, nel, mu, out=o, c=2.0)
        Ec = energy(H, S, bl, nel, mu, loops='cycles', c=2.0); Ez = energy(H, S, bl, nel, mu, loops='zeta', c=2.0)
        errT = [energy(H, S, bl, nel, mu, loops='zeta', T=T, c=2.0)-Ee for T in range(4)]
        print('%-17s %-5s %11.6f %12.6f %12.6f %12.6f  %.0e %4d  | ' % (name, not no, Ee, Et, Ec, Ez, o['resid'], o['nit']) + ' '.join('%+.4f' % e for e in errT))
