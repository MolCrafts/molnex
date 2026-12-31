"""Amortisation test: is the pair-model energy usable WITHOUT the inner minimisation?
Pair parameters are optimised once (reference geometry), then transported by a geometric rule."""
import numpy as np
from fsgo import *
from fsgo_mols import *

def rot(phi):
    p = np.radians(phi); return np.array([[np.cos(p), -np.sin(p), 0], [np.sin(p), np.cos(p), 0], [0, 0, 1]])

# ---- ethane torsion
def ethane(phi, rcc=1.531 * A2B, rch=1.096 * A2B, hcc=np.radians(111.2)):
    Rs = [[0, 0, -rcc / 2], [0, 0, rcc / 2]]
    for k in range(3):
        p = 2 * np.pi * k / 3; Rs.append([rch * np.sin(hcc) * np.cos(p), rch * np.sin(hcc) * np.sin(p), -rcc / 2 + rch * np.cos(hcc)])
    for k in range(3):
        p = 2 * np.pi * k / 3 + np.radians(phi); Rs.append([rch * np.sin(hcc) * np.cos(p), rch * np.sin(hcc) * np.sin(p), rcc / 2 - rch * np.cos(hcc)])
    return np.array([6., 6, 1, 1, 1, 1, 1, 1]), np.array(Rs)
Zs, Rs = ethane(60)
c0, a0 = guess(Zs, Rs, [(0, 1)] + [(0, i) for i in (2, 3, 4)] + [(1, i) for i in (5, 6, 7)], {})
e60, c60, a60 = optimise(c0, a0, Zs, Rs)
# pair order: core0, core1, CC, CH(0)x3, CH(1)x3 ; rotate last three with the methyl
print('ethane torsion: phi   relaxed   frozen-transported   (kcal/mol rel. staggered)   max |dE/dxi| at transported xi')
for phi in [60, 45, 30, 15, 0]:
    Zs, Rs = ethane(phi)
    c = c60.copy(); c[6:9] = c60[6:9] @ rot(phi - 60).T
    ef = energy(c, a60, Zs, Rs)
    er, _, _ = optimise(c, a60, Zs, Rs)
    g = csgrad(lambda x: energy(*unpack(x, 9), Zs, Rs), pack(c, a60))
    print(f'  {phi:3d} {(er - e60) * HART2KCAL:8.3f} {(ef - e60) * HART2KCAL:8.3f}    {np.abs(g).max():.2e}')

# ---- H2 stretch: pair at midpoint with FIXED exponent (from R=1.4) vs relaxed exponent
print('H2: R  E_relaxed  E_frozen-exponent  diff(kcal/mol)')
_, _, aeq = optimise(np.zeros((1, 3)), [0.33], [1, 1], np.array([[0, 0, -0.7], [0, 0, 0.7]]))
for R in [1.0, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0]:
    Rs = np.array([[0, 0, -R / 2], [0, 0, R / 2]])
    er, _, _ = optimise(np.zeros((1, 3)), aeq, [1, 1], Rs); ef = energy(np.zeros((1, 3)), aeq, np.ones(2), Rs)
    print(f'  {R:4.1f} {er:10.5f} {ef:10.5f} {(ef - er) * HART2KCAL:8.2f}')

# ---- CH4: one C-H stretch, bond pair transported at fixed fraction along the bond
d = 1.087 * A2B / np.sqrt(3)
Rs0 = np.array([[0, 0, 0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]]); Zs = np.array([6., 1, 1, 1, 1])
c0, a0 = guess(Zs, Rs0, [(0, i) for i in range(1, 5)], {})
e0, c, a = optimise(c0, a0, Zs, Rs0)
frac = np.linalg.norm(c[1]) / np.linalg.norm(Rs0[1])
print('CH4 single C-H stretch: scale  relaxed  transported(fixed fraction %.3f, fixed exponent)  (kcal/mol)' % frac)
for s in [0.85, 0.92, 1.0, 1.08, 1.15, 1.3, 1.5]:
    Rs = Rs0.copy(); Rs[1] *= s
    ct = c.copy(); ct[1] = frac * Rs[1]
    ef = energy(ct, a, Zs, Rs); er, _, _ = optimise(ct, a, Zs, Rs)
    print(f'  {s:5.2f} {(er - e0) * HART2KCAL:8.2f} {(ef - e0) * HART2KCAL:8.2f}')
