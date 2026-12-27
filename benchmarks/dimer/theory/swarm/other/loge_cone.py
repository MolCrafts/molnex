"""Strict loge (disjoint-support pair orbital) ansatz: angular kinetic penalty for four equal cones
(solid angle pi each, half-angle 60 deg) around a tetravalent atom. Lowest Dirichlet angular
eigenfunction is P_nu(cos theta) with P_nu(cos 60)=0; compare nu(nu+1) with sp3 hybrid <l(l+1)>=1.5."""
import numpy as np
from scipy.special import lpmv
from scipy.optimize import brentq
for half in [90, 60]:
    nu = brentq(lambda v: lpmv(0, v, np.cos(np.radians(half))), 0.3, 2.5)
    print(f'cone half-angle {half}: nu={nu:.4f}  nu(nu+1)={nu*(nu+1):.3f}')
nu = brentq(lambda v: lpmv(0, v, 0.5), 0.3, 2.5)
r2 = 3.14 ** 2 / (8 * 1.5)   # hydrogenic <r^-2> for 2p, Zeff=3.14 (carbon, Slater)
print('excess angular kinetic energy per electron ~ (nu(nu+1)-1.5)/2 * <r^-2> =', (nu * (nu + 1) - 1.5) / 2 * r2, 'Ha  (x8 valence electrons =', 8 * (nu * (nu + 1) - 1.5) / 2 * r2, 'Ha)')
