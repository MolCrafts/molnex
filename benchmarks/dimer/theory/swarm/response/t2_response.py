"""Charges, dipoles and polarisabilities of the local functionals against exact tight binding (toy sp models)."""
import numpy as np, time
from core import *
np.set_printoptions(precision=3, suppress=True, linewidth=200)
A2V = KE  # alpha in e*A^2/V times 14.40 = alpha in A^3
def row(tb, f, J):
    a, p, q, E = SCC(f, J).polarizability()
    return E, q, p, a * A2V
print("alpha in A^3 (diagonal xx yy zz), dipole in e*A, charges in e.  bare = no Coulomb; scc = Gaussian-charge monopole Coulomb with self-energy")
for name, tb in (("HF-like", hf()), ("water-like", water()), ("ethylene-like", ethylene()), ("propane-like", alkane(3))):
    heavy = [i for i in range(tb.na) if tb.dims[i] > 1]
    for lab, J in (("bare", None), ("scc ", tb.coulomb())):
        print("%s [%s]" % (name, lab))
        for f in (Exact(tb), Pinch(tb), BondPinch(tb)):
            E, q, p, a = row(tb, f, J)
            print("   %-6s E %10.4f  q(heavy) %s  |dip| %.3f  alpha %s  iso %.3f" % (f.name, E, q[heavy], np.linalg.norm(p), np.diag(a), np.trace(a) / 3))
print("\ndecomposition for water-like, bare: on-site s-p dipole switched off (charge flow only) / positions collapsed (on-site polarisation only)")
tb = water()
tb_cf = TB(tb.pos, tb.eps, {b: tb.hop[b] for b in tb.bonds}, tb.nval, None, tb.U)
tb_os = TB(tb.pos * 0, tb.eps, {b: tb.hop[b] for b in tb.bonds}, tb.nval, tb.dip, tb.U)
for lab, m in (("charge flow only", tb_cf), ("on-site only", tb_os)):
    print("   %-17s" % lab, " | ".join("%s %s" % (f.name, np.diag(row(m, f, None)[3])) for f in (Exact(m), Pinch(m), BondPinch(m))))
print("\nnon-linear response (saturation), HF-like along the bond, scc: induced dipole / field")
tb = hf(); J = tb.coulomb()
for f in (Exact(tb), Pinch(tb), BondPinch(tb)):
    s = SCC(f, J); E0, P0, dn0 = s.solve(); out = []
    for F in (0.01, 0.5, 2.0, 5.0):
        _, P, _ = s.solve(tb.fieldV([0, 0, F]), dn0); out.append((tb.dipole(P) - tb.dipole(P0))[2] / F * A2V)
    print("   %-6s F=0.01,0.5,2,5 V/A :" % f.name, np.round(out, 4))
