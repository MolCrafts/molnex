"""T2: spin-1/2 Heisenberg VB model  H = -sum K_e P_singlet(e)  (exact ED) versus
  PP    : best single Lewis (perfect-pairing) structure  -> rigorous upper bound
  AND   : Anderson site-star decomposition (half of each K per end) -> rigorous lower bound
  LEWIS : E = -sum K_e/4 - theta ln sum_matchings prod (exp(3K_e/4theta)-1)   (one theta, fitted on linear H3)
  bond singlet probability: exact <P_s> vs model -dE/dK_e
"""
import numpy as np, itertools
from scipy.optimize import brentq
from vb_lib import *

def lewis(n, bonds, th):
    w = {(i, j): np.expm1(0.75 * K / th) for i, j, K in bonds}
    return -sum(K for *_, K in bonds) / 4 - th * np.log(matchZ(n, w))
def pp(n, bonds):
    best = 0
    def rec(k, used, val):
        nonlocal best
        best = max(best, val)
        for m in range(k, len(bonds)):
            i, j, K = bonds[m]
            if not (used >> i) & 1 and not (used >> j) & 1:
                rec(m + 1, used | (1 << i) | (1 << j), val + 0.75 * K)
    rec(0, 0, 0.0)
    return -sum(K for *_, K in bonds) / 4 - best
def anderson(n, bonds):
    tot = 0
    for c in range(n):
        star = [(i, j, K / 2) for i, j, K in bonds if c in (i, j)]
        if not star: continue
        sites = sorted({c} | {i for i, j, K in star} | {j for i, j, K in star})
        mp = {s: a for a, s in enumerate(sites)}
        # all multiplicities: take the global minimum over Sz sectors (lowest sector contains all S)
        tot += heis(len(sites), [(mp[i], mp[j], K) for i, j, K in star])[0]
    return tot

B = lambda d: [(i, j, K) for (i, j), K in d.items()]
th = brentq(lambda t: lewis(3, B(chain(3)), t) + 1.5, 0.05, 3)
print(f"theta fitted on linear H3: {th:.4f} K")
cases = [("H2", 2, B(chain(2))), ("H3 linear (allyl)", 3, B(chain(3))), ("H3 triangle", 3, B(ring(3))),
         ("H4 linear (butadiene)", 4, B(chain(4))), ("H4 square (CBD)", 4, B(ring(4))),
         ("H4 tetrahedron", 4, [(i, j, 1.0) for i in range(4) for j in range(i)]),
         ("butadiene 1/.6/1", 4, [(0,1,1.0),(1,2,.6),(2,3,1.0)]),
         ("5-ring radical", 5, B(ring(5))), ("benzene", 6, B(ring(6))), ("hexatriene", 6, B(chain(6))),
         ("8-ring", 8, B(ring(8))), ("star-3 (CH3-like)", 4, [(0,1,1.),(0,2,1.),(0,3,1.)]),
         ("star-4", 5, [(0,k,1.) for k in range(1,5)]),
         ("naphthalene", 10, [(i,(i+1)%10,1.0) for i in range(10)]+[(0,5,1.0)])]
print(f"{'case':24s} {'exact':>8s} {'AND(lb)':>8s} {'PP(ub)':>8s} {'mid':>8s} {'LEWIS':>8s} {'err%':>6s}")
for name, n, b in cases:
    e = heis(n, b)[0]; a = anderson(n, b); p = pp(n, b); l = lewis(n, b, th)
    print(f"{name:24s} {e:8.4f} {a:8.4f} {p:8.4f} {(a+p)/2:8.4f} {l:8.4f} {100*(l-e)/abs(e):6.1f}")

print("\nH3 bend: K12=K23=1, K13=x (linear -> equilateral). exact = -(2+x)/2 - |1-x|/2 ")
for x in [0, .25, .5, .75, 1.0]:
    b = [(0,1,1.),(1,2,1.),(0,2,x)]
    print(f"  x={x:4.2f} exact {heis(3,b)[0]:8.4f}  LEWIS {lewis(3,b,th):8.4f}  PP {pp(3,b):8.4f}  AND {anderson(3,b):8.4f}")
print("\nH + H2 exchange path: K12=1-s, K23=s (collinear, K13=0). exact = -(1)/2 - sqrt(K12^2+K23^2-K12K23)/2")
for s in [0, .1, .25, .5]:
    b = [(0,1,1-s),(1,2,s)]
    print(f"  s={s:4.2f} exact {heis(3,b)[0]:8.4f}  LEWIS {lewis(3,b,th):8.4f}")
print("\nrectangle H4: K_a=1 (2 bonds), K_b=x (2 bonds): H2+H2 -> square")
for x in [0, .25, .5, .75, 1.0]:
    b = [(0,1,1.),(2,3,1.),(1,2,x),(0,3,x)]
    print(f"  x={x:4.2f} exact {heis(4,b)[0]:8.4f}  LEWIS {lewis(4,b,th):8.4f}  PP {pp(4,b):8.4f}")

print("\nbond singlet probabilities  exact <P_s>  vs model -dE/dK")
def model_p(n, b, th, h=1e-5):
    out = []
    for m in range(len(b)):
        b2 = list(b); i, j, K = b[m]; b2[m] = (i, j, K + h)
        out.append(-(lewis(n, b2, th) - lewis(n, b, th)) / h)
    return np.array(out)
for name, n, b in [cases[3], cases[6], cases[8], cases[9]]:
    print(f"  {name}: exact {np.round(heis(n,b)[1],3)}  model {np.round(model_p(n,b,th),3)}")
