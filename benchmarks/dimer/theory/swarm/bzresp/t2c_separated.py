"""Task 2c: two separated molecules, no hopping between them.  Net charge on fragment A and polarisability along the separation.
BZ: ONE fixed mu for the pair (inside the common gap).  pinch: shared canonical mu (as tabulated in swarm/response).
Origin of the dipole at the midpoint between the fragment centres (matters only if N is not conserved in the field)."""
import numpy as np, time
from lib import *
np.set_printoptions(precision=4, suppress=True, linewidth=220)
def pair(A, B, R):
    cA = A.pos.mean(0); cB = B.pos.mean(0)
    AB = combine(A, B, cA - cB + np.array([0, 0, R])); AB.pos = AB.pos - cA - np.array([0, 0, R / 2]); return AB
def run(f, J, nA):
    s = SCC(f, J); a, p, q, E = s.polarizability(); return q[:nA].sum(), a[2, 2] * KE
if __name__ == "__main__":
    for name, A, B in (("water-like + HF-like", core.water(), core.hf()), ("hexane-like + ethylene-like", core.alkane(6), core.ethylene())):
        gA, gB = exact_info(A), exact_info(B); lo, hi = max(gA[0], gB[0]), min(gA[1], gB[1]); mu0 = lo + 0.45 * (hi - lo); nA = A.na
        mono = [SCC(core.Exact(m), None).polarizability()[0][2, 2] * KE for m in (A, B)]
        monoJ = [SCC(core.Exact(m), m.coulomb()).polarizability()[0][2, 2] * KE for m in (A, B)]
        print("\n%s: common gap [%.2f, %.2f], mu = %.2f; exact monomer alpha_zz sum: bare %.3f, scc %.3f" % (name, lo, hi, mu0, sum(mono), sum(monoJ)))
        kap = []
        for T in (0, 1, 2):
            k = []
            for m in (A, B):
                b = MBZ.from_tb(m, mu0); h = 1e-2; k.append((b.npop(None, T, mu0 + h).sum() - b.npop(None, T, mu0 - h).sum()) / (2 * h))
            kap.append(k)
        print("   fragment compressibilities dN/dmu (e/eV) at this mu:  " + "  ".join("T=%d A %+.2e B %+.2e" % (T, *k) for T, k in zip((0, 1, 2), kap)))
        print("   [bare]  R(A)   charge on A (e): exact | pinch | BZ T=0 | T=1 | T=2        alpha_RR (A^3): exact | pinch | BZ T=0 | T=1 | T=2")
        for R in (10.0, 20.0, 50.0, 200.0):
            tb = pair(A, B, R)
            rows = [run(f, None, nA) for f in [core.Exact(tb), core.Pinch(tb)] + [BZfun(tb, T, mu0) for T in (0, 1, 2)]]
            print("          %5.0f   %+.5f | %+.5f | %+.5f | %+.5f | %+.6f       %9.3f | %10.3f | %10.3f | %9.3f | %9.4f" % (R, *[r[0] for r in rows], *[r[1] for r in rows]))
        print("   [scc: Gaussian-charge Coulomb with self-energy]")
        for R in (10.0, 50.0):
            tb = pair(A, B, R); J = tb.coulomb(); t0 = time.time()
            rows = [run(f, J, nA) for f in [core.Exact(tb), core.Pinch(tb)] + [BZfun(tb, T, mu0) for T in (1, 2)]]
            print("          %5.0f   charge on A: exact %+.5f | pinch %+.5f | BZ T=1 %+.5f | T=2 %+.6f     alpha_RR: exact %.3f | pinch %.3f | BZ T=1 %.3f | T=2 %.4f   (%.0fs)" % (R, *[r[0] for r in rows], *[r[1] for r in rows], time.time() - t0))
