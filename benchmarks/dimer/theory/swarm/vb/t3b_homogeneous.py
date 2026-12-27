"""T3b: scale-covariant ('fugacity-integrated') Lewis ensemble
   E[D] = -(sin(pi/p)/pi) * int_0^inf dx ln Z_match( w_e = (D_e/x)^p )
 * homogeneous of degree 1 in the bond strengths D_e, size-extensive, exact for an isolated bond
 * closed form for any star: E = -||D||_p  (p-norm monogamy; p=2 is Hueckel/second-moment, London-like)
 * one dimensionless parameter p (correlation strength).  Signed variant keeps cycles: |det(1 - i H_tau)|, tau=(D/x)^(p/2)
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from vb_lib import *

def plewis(n, bonds, p, signed=False):
    c = np.sin(np.pi / p) / np.pi
    if not signed:
        f = lambda x: np.log(matchZ(n, {(i, j): (D / x) ** p for i, j, D in bonds}))
    else:
        def f(x):
            H = np.zeros((n, n))
            for i, j, D in bonds: H[i, j] = H[j, i] = (D / x) ** (p / 2)
            return 0.5 * np.linalg.slogdet(np.eye(n) + H @ H)[1]
    return -c * (quad(f, 0, 1, limit=300)[0] + quad(f, 1, np.inf, limit=300)[0])
B = lambda d, s=1.0: [(i, j, s * K) for (i, j), K in d.items()]
print("check star closed form: star-3 with D=(1,0.7,0.4), p=1.7:", plewis(4, [(0,1,1.),(0,2,.7),(0,3,.4)], 1.7), -(1+.7**1.7+.4**1.7)**(1/1.7))
cases = [("H3 linear/allyl", 3, chain(3)), ("H3 triangle", 3, ring(3)), ("H4 linear/butadiene", 4, chain(4)),
         ("H4 square/CBD", 4, ring(4)), ("benzene", 6, ring(6)), ("hexatriene", 6, chain(6)),
         ("star-3", 4, {(0,1):1.,(0,2):1.,(0,3):1.}), ("star-4", 5, {(0,k):1. for k in range(1,5)})]
print("\nHeisenberg (-K P_s convention), p fitted to linear H3: 2^(1/p)=1.5")
p = np.log(2) / np.log(1.5); print(f"  p={p:.4f}")
print(f"  {'case':22s} {'exact':>8s} {'PLEWIS':>8s} {'err%':>6s} {'signed':>8s} {'err%':>6s}")
for name, n, g in cases + [("8-ring", 8, ring(8)), ("naphthalene", 10, {**ring(10), (0,5):1.0})]:
    e = heis(n, B(g))[0]; a = plewis(n, B(g), p); s = plewis(n, B(g), p, True)
    print(f"  {name:22s} {e:8.4f} {a:8.4f} {100*(a-e)/abs(e):6.1f} {s:8.4f} {100*(s-e)/abs(e):6.1f}")
print("  H+H2 path K12=1-s,K23=s: exact vs p-norm")
for s in [.1, .25, .5]:
    print(f"   s={s}: exact {heis(3,[(0,1,1-s),(1,2,s)])[0]:.4f}  model {-((1-s)**p+s**p)**(1/p):.4f}")
for U in [0.0, 2.0, 4.0, 8.0]:
    D = abs(hub_dimer(1, U)); e3 = hubbard(3, [(0,1,1.),(1,2,1.)], U)
    p = np.log(2) / np.log(abs(e3) / D)
    print(f"\nHubbard U/t={U}: D={D:.4f}, p(H3 fit)={p:.4f}")
    print(f"  {'case':22s} {'exact':>8s} {'PLEWIS':>8s} {'err%':>6s} {'signed':>8s} {'err%':>6s}")
    for name, n, g in cases:
        e = hubbard(n, [(i, j, 1.0) for (i, j) in g], U); a = plewis(n, B(g, D), p); s = plewis(n, B(g, D), p, True)
        print(f"  {name:22s} {e:8.4f} {a:8.4f} {100*(a-e)/abs(e):6.1f} {s:8.4f} {100*(s-e)/abs(e):6.1f}")
