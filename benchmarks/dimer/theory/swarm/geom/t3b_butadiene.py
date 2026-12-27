import numpy as np
from lib import *
from spmodel import *
from geomlib import united, butadiene
print('== butadiene C4H6 (22e) sp model, torsion about central C-C; 180 = s-trans ==')
print(' tau   dE_exact  dE_LM1a  dE_LM1u    abs.err LM1a  LM1u')
res = []
for tau in (180, 120, 90, 0):
    sp, xyz, bonds = butadiene(tau); H, bl = build(sp, xyz, bonds); ub = united(sp, bonds, bl)
    res.append((tau, exact_N(H, 22), l1_N(H, bl, 22)[0], l1_N(H, ub, 22)[0]))
    a, b, c = res[-1][1:]; print('  %3d  %8.4f %8.4f %8.4f    %8.4f %8.4f' % (tau, a-res[0][1], b-res[0][2], c-res[0][3], b-a, c-a), flush=True)
print(' LM-2 (bond-centred fragments, atom blocks, ADMM 4000 its) at fixed mu = exact mid-gap')
out = []
for tau in (180, 90):
    sp, xyz, bonds = butadiene(tau); H, bl = build(sp, xyz, bonds); w = np.linalg.eigvalsh(H); mu = 0.5*(w[10]+w[11])
    e2, _, it = frag_gc(H, bond_frags(bl, bonds), mu, iters=4000, tol=1e-7); out.append((exact_gc(H, mu), e2, l1_solve(H, bl, mu)[0], l1_solve(H, united(sp, bonds, bl), mu)[0]))
    print('  tau=%3d mu=%.3f exact %.4f  LM-2 %.4f (its %d)  LM-1a %.4f  LM-1u %.4f' % (tau, mu, *out[-1][:2], it, *out[-1][2:]), flush=True)
print('  barrier(90-180): exact %.4f  LM-2 %.4f  LM-1a %.4f  LM-1u %.4f' % tuple(out[1][k]-out[0][k] for k in range(4)))
