"""Variant of the bond-resolved functional with a separate lone-pair channel per atom (lone='own')."""
import numpy as np
from core import *
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for name, tb in (("HF-like", hf()), ("water-like", water()), ("ethylene-like", ethylene()), ("propane-like", alkane(3))):
    heavy = [i for i in range(tb.na) if tb.dims[i] > 1]
    for lab, J in (("bare", None), ("scc ", tb.coulomb())):
        print("%s [%s]" % (name, lab))
        for f, fn in ((Exact(tb), "exact"), (Pinch(tb), "pinch"), (BondPinch(tb), "bond/share"), (BondPinch(tb, lone="own"), "bond/own"), (BondPinch(tb, lone="own", eta=0.3), "bond/own eta=.3")):
            a, p, q, E = SCC(f, J).polarizability(); a = a * KE
            print("   %-16s E %10.4f  q(heavy) %s  |dip| %.3f  alpha %s  iso %.3f  %s" % (fn, E, q[heavy], np.linalg.norm(p), np.diag(a), np.trace(a) / 3, ("res %.0e" % f.res) if hasattr(f, "res") else ""))
