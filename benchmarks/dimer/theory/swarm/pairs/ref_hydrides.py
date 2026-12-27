from mols import *
from scipy.optimize import minimize as mini
for bas in ['sto-3g', '6-31g*']:
    r = mini(lambda q: rhf([8, 1, 1], onp.array(g_h2o(q)), bas), [1.8, 1.8], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-8))
    print(bas, 'H2O r', r.x[0] / A2B, 'angle', onp.degrees(r.x[1]), 'E', r.fun)
    r = mini(lambda q: rhf([7, 1, 1, 1], onp.array(g_nh3(q)), bas), [1.9, 1.2], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-8))
    rp = mini(lambda q: rhf([7, 1, 1, 1], onp.array(g_nh3_planar(q)), bas), [1.88], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-8))
    print(bas, 'NH3 r', r.x[0] / A2B, 'HNH', hnh(r.x[1]), 'E', r.fun, 'inversion barrier', (rp.fun - r.fun) * KCAL)
