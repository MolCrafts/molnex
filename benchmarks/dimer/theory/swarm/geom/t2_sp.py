import numpy as np
from lib import *
from spmodel import *
print('== ethylene twist, sp model (12 e), nearest-neighbour hoppings ==')
for hch in (120.0,):
    res = []
    for phi in (0, 30, 60, 90):
        sp, xyz, bonds = ethylene(phi, hch); H, bl = build(sp, xyz, bonds)
        Ex = exact_N(H, 12); Efs = fs_N(H, bl, 12)[0]; E1, mu = l1_N(H, bl, 12)
        res.append((phi, Ex, Efs, E1, mu))
    print(' HCH=%.0f  phi  exact  dE_exact  dE_FS  dE_LM1   (abs err LM1 at phi, mu)' % hch)
    for phi, Ex, Efs, E1, mu in res:
        print('   %3d %10.4f %8.4f %8.4f %8.4f   %8.4f %7.3f' % (phi, Ex, Ex-res[0][1], Efs-res[0][2], E1-res[0][3], E1-Ex, mu))
print('== star molecules: LM-1 vs exact (should coincide) ==')
def tet(theta_deg, n=4):
    # n H on a cone around z with apex-pair angle derived: all H at polar angle t; n=4 -> C4v-like umbrella is not what we want, use D2d squash
    t = np.radians(theta_deg/2)
    return [[np.sin(t), 0, np.cos(t)], [-np.sin(t), 0, np.cos(t)], [0, np.sin(t), -np.cos(t)], [0, -np.sin(t), -np.cos(t)]]
print(' methane-like CH4 (8e), D2d squash: HCH angle  exact  LM-1  FS')
out = []
for th in np.arange(80, 141, 5.0):
    sp, xyz, b = xh_n(tet(th)); H, bl = build(sp, xyz, b)
    out.append((th, exact_N(H, 8), l1_N(H, bl, 8)[0], fs_N(H, bl, 8)[0]))
for o in out: print('   %5.1f %10.4f %10.4f %10.4f' % o)
o = np.array(out); print('  argmin angle: exact %.1f  LM-1 %.1f  FS %.1f' % tuple(o[np.argmin(o[:, k]), 0] for k in (1, 2, 3)))
print(' water-like XH2 (8e; X: es=-29, ep=-14): HXH angle  exact  LM-1  FS')
out = []
for th in np.arange(70, 181, 10.0):
    t = np.radians(th/2); sp, xyz, b = xh_n([[np.sin(t), 0, np.cos(t)], [-np.sin(t), 0, np.cos(t)]]); H, bl = build(sp, xyz, b, es=-29.0, ep=-14.0)
    out.append((th, exact_N(H, 8), l1_N(H, bl, 8)[0], fs_N(H, bl, 8)[0]))
for o in out: print('   %5.1f %10.4f %10.4f %10.4f' % o)
