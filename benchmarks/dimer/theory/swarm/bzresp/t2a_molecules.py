"""Task 2a: charges, dipoles, polarisabilities of small sp molecules: exact / atom pinch / BZ(T).  bare and SCC (Gaussian monopole Coulomb with self-energy).
BZ uses fixed mu = exact mid-gap of the bare model.  PE: energy-consistent density (alpha = -d2E/dF2); PG: local-Green's-function density."""
import numpy as np, time
from lib import *
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def row(f, J):
    s = SCC(f, J); a, p, q, E = s.polarizability(); return E, q, p, a * KE
print("alpha in A^3 (xx yy zz), dipole e*A, charges e")
for name, tb in (("HF-like", core.hf()), ("water-like", core.water()), ("ethylene-like", core.ethylene()), ("propane-like", core.alkane(3))):
    heavy = [i for i in range(tb.na) if tb.dims[i] > 1]; mu = exact_info(tb)[2]
    for lab, J in (("bare", None), ("scc ", tb.coulomb())):
        print("%s [%s]" % (name, lab)); t0 = time.time()
        funs = [("exact", core.Exact(tb)), ("pinch", core.Pinch(tb))] + [("BZ T=%d PE" % T, BZfun(tb, T, mu)) for T in (0, 1, 2)] + [("BZ T=inf", BZfun(tb, None, mu))] + [("BZ T=%d PG" % T, BZfun(tb, T, mu, key="PG")) for T in (0, 1)]
        for fn, f in funs:
            E, q, p, a = row(f, J)
            print("   %-11s E %10.4f  q(heavy) %s  N-err %+.4f |dip| %.3f  alpha %s  iso %.3f" % (fn, E, q[heavy], -q.sum(), np.linalg.norm(p), np.diag(a), np.trace(a) / 3))
        print("   (%.0fs)" % (time.time() - t0))
print("\ndecomposition for water-like, bare (exact at T>=0 for PE): charge flow only (on-site s-p dipole operator off) / on-site only (positions collapsed)")
tb = core.water(); mu = exact_info(tb)[2]
tb_cf = core.TB(tb.pos, tb.eps, {b: tb.hop[b] for b in tb.bonds}, tb.nval, None, tb.U)
tb_os = core.TB(tb.pos * 0, tb.eps, {b: tb.hop[b] for b in tb.bonds}, tb.nval, tb.dip, tb.U)
for lab, m in (("charge flow only", tb_cf), ("on-site only", tb_os)):
    print("   %-17s" % lab, " | ".join("%s %s" % (n, np.diag(row(f, None)[3])) for n, f in (("exact", core.Exact(m)), ("pinch", core.Pinch(m)), ("BZ T=0 PE", BZfun(m, 0, mu)), ("BZ T=0 PG", BZfun(m, 0, mu, key="PG")))))
print("\nsame decomposition for propane-like, bare")
tb = core.alkane(3); mu = exact_info(tb)[2]
tb_cf = core.TB(tb.pos, tb.eps, {b: tb.hop[b] for b in tb.bonds}, tb.nval, None, tb.U)
tb_os = core.TB(tb.pos * 0, tb.eps, {b: tb.hop[b] for b in tb.bonds}, tb.nval, tb.dip, tb.U)
for lab, m in (("charge flow only", tb_cf), ("on-site only", tb_os)):
    print("   %-17s" % lab, " | ".join("%s %s" % (n, np.diag(row(f, None)[3])) for n, f in (("exact", core.Exact(m)), ("pinch", core.Pinch(m)), ("BZ T=0", BZfun(m, 0, mu)), ("BZ T=1", BZfun(m, 1, mu)))))
print("\nnon-linear response, HF-like and water-like along z, scc: induced dipole / field (A^3)")
for name, tb in (("HF-like", core.hf()), ("water-like", core.water())):
    J = tb.coulomb(); mu = exact_info(tb)[2]
    for fn, f in (("exact", core.Exact(tb)), ("pinch", core.Pinch(tb)), ("BZ T=0 PE", BZfun(tb, 0, mu))):
        s = SCC(f, J); E0, P0, dn0 = s.solve(); out = []
        for F in (0.01, 0.5, 2.0, 5.0):
            _, P, _ = s.solve(tb.fieldV([0, 0, F]), dn0); out.append((tb.dipole(P) - tb.dipole(P0))[2] / F * KE)
        print("   %-10s %-10s F=0.01,0.5,2,5 V/A :" % (name, fn), np.round(out, 4))
