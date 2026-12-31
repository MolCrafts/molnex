"""T3: half-filled Hubbard molecules (exact ED) vs local closed forms, all calibrated ONLY on the exact dimer.
  LEWIS : -theta ln Z_match(w = exp(D_e/theta)-1), D_e = exact dimer binding; theta fitted on linear H3 at each U
  GDET  : Tr[theta - sqrt(theta^2+H^2)], theta=U/4   (= gapped Coulson integral of ln det(1+H^2/(x^2+theta^2)); cycles kept)
  GMAT  : -(2/pi) int dx ln Z_match(w = t^2/(x^2+theta^2))   (cycles removed: gauge-averaged)
Energies in units of t."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from vb_lib import *

def lewis(n, hop, U, th):
    return -th * np.log(matchZ(n, {(i, j): np.expm1(-hub_dimer(t, U) / th) for i, j, t in hop}))
def gdet(n, hop, U):
    H = np.zeros((n, n))
    for i, j, t in hop: H[i, j] = H[j, i] = -t
    th = U / 4
    return np.sum(th - np.sqrt(th * th + np.linalg.eigvalsh(H) ** 2))
def gmat(n, hop, U):
    th = U / 4
    f = lambda x: np.log(matchZ(n, {(i, j): t * t / (x * x + th * th) for i, j, t in hop}))
    return -2 / np.pi * (quad(f, 0, 1, limit=200)[0] + quad(f, 1, np.inf, limit=200)[0])
H = lambda d: [(i, j, t) for (i, j), t in d.items()]
cases = [("H3 linear/allyl", 3, H(chain(3))), ("H3 triangle", 3, H(ring(3))), ("H4 linear/butadiene", 4, H(chain(4))),
         ("H4 square/CBD", 4, H(ring(4))), ("benzene", 6, H(ring(6))), ("hexatriene", 6, H(chain(6))),
         ("star-3", 4, [(0,1,1.),(0,2,1.),(0,3,1.)])]
for U in [0.0, 2.0, 4.0, 8.0, 16.0]:
    ex3 = hubbard(3, H(chain(3)), U)
    try: th = brentq(lambda x: lewis(3, H(chain(3)), U, x) - ex3, 1e-2, 50)
    except ValueError: th = np.nan
    print(f"\nU/t={U}: dimer {hub_dimer(1,U):.4f}; theta_res(H3 fit)={th:.4f}  theta/D={th/abs(hub_dimer(1,U)):.3f}")
    print(f"  {'case':22s} {'exact':>8s} {'LEWIS':>8s} {'GDET':>8s} {'GMAT':>8s}")
    for name, n, hop in cases:
        e = hubbard(n, hop, U)
        print(f"  {name:22s} {e:8.4f} {lewis(n,hop,U,th):8.4f} {gdet(n,hop,U):8.4f} {gmat(n,hop,U):8.4f}")
    # aromaticity discriminator: E(benzene)/6 - E(hexatriene)/6 and E(CBD)/4 - E(butadiene)/4
    for lab, f in [("exact", lambda n, h: hubbard(n, h, U)), ("LEWIS", lambda n, h: lewis(n, h, U, th)), ("GDET", lambda n, h: gdet(n, h, U)), ("GMAT", lambda n, h: gmat(n, h, U))]:
        print(f"    ring-closure energy [{lab:5s}]  6-ring - hexatriene: {f(6,H(ring(6)))-f(6,H(chain(6))):+.4f}   4-ring - butadiene: {f(4,H(ring(4)))-f(4,H(chain(4))):+.4f}")
