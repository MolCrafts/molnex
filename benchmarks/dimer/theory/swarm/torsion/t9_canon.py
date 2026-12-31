"""Canonical (max over mu) torsion profiles for the cheap closed-form candidates and star*, toy ethylene and toy C4H6.
'chan' = review 6.2 scalar-channel bound: sum_a [ s - w / (2 s (sqrt(q)+s)^2) ]."""
import sys, numpy as np
from lib import *
from t4_c4h6 import c4h6
def chan(X, blocks):
    M = X @ X; n = len(X); tot = 0.0
    for b in blocks:
        w_, v = np.linalg.eigh(M[np.ix_(b, b)])
        for s2, u in zip(w_, v.T):
            s = np.sqrt(max(s2, 1e-14)); uu = np.zeros(n); uu[b] = u; r = M @ uu - s2 * uu; w = r @ r
            tot += s - (w / (2 * s * (np.sqrt(r @ M @ r / w) + s)**2) if w > 1e-18 else 0.0)
    return tot
def run(name, make, N, angles, meth):
    print(name); ref = None; print("phi      exact " + " ".join("%9s" % k for k in meth))
    for phi in angles:
        H, at = make(phi)[:2]; row = [np.linalg.eigvalsh(H)[:N].sum()] + [canonical(H, N, lambda X: f(X, at))[0] for f in meth.values()]
        if ref is None: ref = row; print("abs  " + " ".join("%9.4f" % v for v in row))
        print("%4.0f " % phi + " ".join("%+9.4f" % (v - r) for v, r in zip(row, ref))); sys.stdout.flush()
meth = {"atom": atom_level, "pair2": pair2, "chan": chan, "Kry2": krylov2, "Kry3": lambda X, at: krylov2(X, at, 3), "star*": lambda X, at: share_min(X, at)[0]}
if __name__ == "__main__":
  m1 = dict(meth); m1.pop("star*")
  run("toy ethylene (star* canonical: see t2)", ethylene, 6, (0.0, 30, 60, 90), m1)
  run("toy C4H6, central twist", c4h6, 11, (0.0, 30, 60, 90), meth)
