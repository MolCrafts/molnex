"""Toy ethylene torsion (pinch_check3 Hamiltonian), canonical (max over mu), 6 occupied levels per spin, eV, relative to planar."""
import numpy as np
from lib import *
atoms = None
bonds = [list(range(8))] + [[0, 1, 2, 3, 8], [0, 1, 2, 3, 9], [4, 5, 6, 7, 10], [4, 5, 6, 7, 11]]
meth = {
 "atom":   lambda X: atom_level(X, atoms),
 "pair2":  lambda X: pair2(X, atoms),
 "mergedCC": lambda X: atom_level(X, [list(range(8))] + [[i] for i in range(8, 12)]),
 "Kry2":   lambda X: krylov2(X, atoms),
 "Kry3":   lambda X: krylov2(X, atoms, 3),
 "star*":  lambda X: share_min(X, atoms)[0],
 "starMM1": lambda X: share_mm(X, atoms, 1)[1],
 "starMM4": lambda X: share_mm(X, atoms, 4)[4],
 "bond*":  lambda X: share_min(X, bonds)[0],
}
ref = {}; print("phi    exact   " + " ".join("%9s" % k for k in meth))
for phi in (0.0, 15, 30, 45, 60, 75, 90):
    H, atoms = ethylene(phi); ex = np.linalg.eigvalsh(H)[:6].sum(); row = {k: canonical(H, 6, f)[0] for k, f in meth.items()}
    if not ref: ref = dict(row, exact=ex); print("abs  %9.4f " % ex + " ".join("%9.4f" % row[k] for k in meth))
    print("%4.0f %+9.4f " % (phi, ex - ref["exact"]) + " ".join("%+9.4f" % (row[k] - ref[k]) for k in meth))
