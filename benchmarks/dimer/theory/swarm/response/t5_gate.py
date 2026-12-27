"""Gated family between the shared-mu pinch (kappa=inf) and the bond-resolved pinch (kappa=0):
dual term -kappa_i/2 (lam_b - lam_b')^2 for the bonds b,b' meeting at atom i.  One-orbital dimerised chain, scc."""
import numpy as np
from scipy.optimize import brentq
from core import *
azz = lambda f, J: SCC(f, J).polarizability()[0][2, 2] * KE
ns = [2, 4, 6, 8, 12, 16, 24]
ex = {n: azz(Exact(chain(n)), chain(n).coulomb()) for n in ns}
pi = {n: azz(Pinch(chain(n)), chain(n).coulomb()) for n in ns}
tb = chain(12); J = tb.coulomb()
k = brentq(lambda lk: azz(BondPinch(tb, eta=1e-3, kappa=np.exp(lk)), J) - ex[12], np.log(1e-3), np.log(1e2), xtol=1e-4)
k = np.exp(k)
print("kappa fitted on n=12: %.4f 1/eV" % k)
print("   n      exact    pinch(shared mu)   bond(kappa=0)   gated(kappa fit at n=12)   E_gated-E_pinch (eV)")
for n in ns:
    tb = chain(n); J = tb.coulomb()
    g = BondPinch(tb, eta=1e-3, kappa=k)
    print("   %2d  %9.3f  %9.3f        %9.3f       %9.3f                 %.2e" % (n, ex[n], pi[n], azz(BondPinch(tb, eta=1e-3), J), azz(g, J), g.band(tb.zeroV())[0] - Pinch(tb).band(tb.zeroV())[0]))
print("large kappa recovers the shared-mu pinch: n=8, kappa=1e4: %.3f (pinch %.3f)" % (azz(BondPinch(chain(8), eta=1e-3, kappa=1e4), chain(8).coulomb()), pi[8]))
print("heteropolar chain (alternating eps = +-1 eV), n=12, bare: zero-field charges on atoms 0..3")
tb = chain(12, eps=np.array([1.0, -1.0] * 6))
for f, nm in ((Exact(tb), "exact"), (Pinch(tb), "pinch"), (BondPinch(tb, eta=1e-3), "bond"), (BondPinch(tb, eta=1e-3, kappa=k), "gated")):
    a, p, q, E = SCC(f, None).polarizability()
    print("   %-6s q %s  E %.4f  alpha_zz %.2f" % (nm, np.round(q[:4], 4), E, a[2, 2] * KE))
