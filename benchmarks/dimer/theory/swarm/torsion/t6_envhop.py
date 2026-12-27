"""Review candidate (b): two-sided environment-dependent pi hopping h_pi = t L_{i\\j} P_perp L_{j\\i},
L = P_perp (1 + alpha G_p)^-1 P_perp, G_p = p-block of sum_{k != j} h_ik h_ik^T.  Atom-pinched functional on the modified H'.
Toy ethylene, canonical, per spin, eV relative to planar.  Reference = exact TB of the ORIGINAL H."""
import numpy as np
from lib import *
def modified(phi, alpha, t=-1.55):
    H, at = ethylene(phi); e = np.array([0, 0, 1.0]); P = np.eye(3) - np.outer(e, e); L = []
    for c in (0, 1):
        G = np.zeros((3, 3))
        for j in (8 + 2 * c, 9 + 2 * c): v = H[4 * c + 1:4 * c + 4, j]; G += np.outer(v, v)
        L.append(P @ np.linalg.inv(np.eye(3) + alpha * G) @ P)
    Hm = H.copy(); B = Hm[1:4, 5:8] - (-1.55) * P + t * L[0] @ P @ L[1]; Hm[1:4, 5:8] = B; Hm[5:8, 1:4] = B.T
    return H, Hm, at
print("alpha   phi:    30       60       90     (exact original: +0.1535 +0.5962 +1.2707)")
for alpha in (0.0, 0.003, 0.01, 0.02, 0.05, 0.2, 5.0):
    r_at, r_ex = [], []
    for phi in (0.0, 30, 60, 90):
        H, Hm, at = modified(phi, alpha); r_at.append(canonical(Hm, 6, lambda X: atom_level(X, at))[0]); r_ex.append(np.linalg.eigvalsh(Hm)[:6].sum())
    print("%6.3f atom-pinched(H'): %s | exact TB(H'): %s | planar abs %.3f / %.3f" % (alpha, " ".join("%+.4f" % (v - r_at[0]) for v in r_at[1:]), " ".join("%+.4f" % (v - r_ex[0]) for v in r_ex[1:]), r_at[0], r_ex[0]))
