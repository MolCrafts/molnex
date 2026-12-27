"""Toy ethylene at FIXED mu = -9.0 eV (inside the gap for phi < 90): Omega + mu N, per spin, relative to planar."""
import numpy as np
from lib import *
from t9_canon import chan
bo = [list(range(8)), [0, 1, 2, 3, 8], [0, 1, 2, 3, 9], [4, 5, 6, 7, 10], [4, 5, 6, 7, 11]]
meth = {"atom": atom_level, "mergedCC": lambda X, at: atom_level(X, [list(range(8))] + at[2:]), "pair2": pair2, "chan": chan, "Kry2": krylov2, "Kry3": lambda X, at: krylov2(X, at, 3),
        "star*": lambda X, at: share_min(X, at)[0], "bond*": lambda X, at: share_min(X, bo)[0]}
ref = None; print("phi      exact " + " ".join("%9s" % k for k in meth))
for phi in (0.0, 30, 60, 85):
    H, at = ethylene(phi); X = H + 9.0 * np.eye(12); om = lambda t: 0.5 * np.trace(X) - 0.5 * t - 9.0 * 6
    row = [np.linalg.eigvalsh(H)[:6].sum()] + [om(f(X, at)) for f in meth.values()]
    if ref is None: ref = row; print("abs  " + " ".join("%9.4f" % v for v in row))
    print("%4.0f " % phi + " ".join("%+9.4f" % (v - r) for v, r in zip(row, ref)))
