"""Task 2d: lone pairs in molecules that are NOT exact at small T: O inserted into the alkane toy (ether-like: C replaced by O, its two H removed;
alcohol-like: terminal C replaced by O, one H kept).  bare and SCC; fixed mid-gap mu."""
import numpy as np, time
from lib import *
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def oxy(n, k, keep):
    tb = core.alkane(n); sym = ["C"] * n + ["H"] * (tb.na - n); pos = tb.pos.copy()
    hs = [i for i in range(n, tb.na) if np.argmin(np.linalg.norm(pos[:n] - pos[i], axis=1)) == k]
    drop = hs[keep:]; sym[k] = "O"; idx = [i for i in range(tb.na) if i not in drop]
    return core.molecule([sym[i] for i in idx], pos[idx]), [sym[i] for i in idx]
cases = [("diethyl-ether-like  C2-O-C2", oxy(5, 2, 0)), ("dipropyl-ether-like C3-O-C3", oxy(7, 3, 0)), ("pentanol-like C5-OH", oxy(6, 0, 1)), ("octanol-like C8-OH", oxy(9, 0, 1))]
for name, (tb, sym) in cases:
    io = sym.index("O"); mu = exact_info(tb)[2]; ho, lu, _ = exact_info(tb)
    print("%s  (%d atoms, HOMO %.2f LUMO %.2f)" % (name, tb.na, ho, lu))
    for lab, J in (("bare", None), ("scc ", tb.coulomb())):
        t0 = time.time()
        funs = [("exact", core.Exact(tb)), ("pinch", core.Pinch(tb))] + [("BZ T=%d" % T, BZfun(tb, T, mu)) for T in ((0, 1, 2, 3) if J is None else (1, 2))]
        for fn, f in funs:
            s = SCC(f, J); a, p, q, E = s.polarizability(); a = a * KE
            Pq = s.solve()[1][io]
            print("   [%s] %-7s E %10.4f  q(O) %+.4f  O atomic dipole %s  n_p(O) %s  N-err %+.5f  |dip| %.4f  alpha %s iso %.3f" % (lab, fn, E, q[io], -4 * core.DSP * Pq[0, 1:], 2 * np.linalg.eigvalsh(Pq[1:, 1:]), -q.sum(), np.linalg.norm(p), np.diag(a), np.trace(a) / 3))
        print("   (%.0fs)" % (time.time() - t0))
