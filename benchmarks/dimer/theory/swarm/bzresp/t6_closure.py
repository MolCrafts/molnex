"""Closure dependence: 'bare' start (messages = Green's functions of finite truncated cover trees: an insulating closure) vs the metallic sqrt closure.
The plateau (integer N for mu in the gap) is a property of the closure, not of T."""
import numpy as np, time
from lib import *
from t3_scf import hess, comps
from t2c_separated import pair
np.set_printoptions(precision=4, suppress=True, linewidth=220)
print("A. long alkanes, bare, fixed mid-gap mu: alpha_zz (A^3), N error (e), E error (eV)")
for n in (8, 12, 16, 24):
    tb = core.alkane(n); mu = exact_info(tb)[2]; t0 = time.time(); ex = SCC(core.Exact(tb), None).polarizability(); out = []
    for st in ("sqrt", "bare"):
        for T in (1, 2, 3):
            a, p, q, E = SCC(BZfun(tb, T, mu, start=st), None).polarizability(); out.append("%s T=%d %7.3f (N %+.0e, E %+.4f)" % (st, T, a[2, 2] * KE, -q.sum(), E - ex[3]))
    print("   n=%2d exact %7.3f | " % (n, ex[0][2, 2] * KE) + " | ".join(out) + "  (%.0fs)" % (time.time() - t0))
print("B. hexane-like + ethylene-like separated by R, bare, one fixed mu: charge on hexane (e) and alpha_RR (A^3); exact alpha 7.022")
A, B = core.alkane(6), core.ethylene(); gA, gB = exact_info(A), exact_info(B); lo, hi = max(gA[0], gB[0]), min(gA[1], gB[1]); mu0 = lo + 0.45 * (hi - lo)
for R in (10.0, 50.0, 200.0):
    tb = pair(A, B, R); out = []
    for st in ("sqrt", "bare"):
        for T in (1, 2):
            a, p, q, E = SCC(BZfun(tb, T, mu0, start=st), None).polarizability(); out.append("%s T=%d q_A %+.1e alpha %8.3f" % (st, T, q[:A.na].sum(), a[2, 2] * KE))
    print("   R=%5.0f  " % R + " | ".join(out))
print("C. concavity with the bare start: max eigenvalue of d2E/dv dv (scalar site potentials; e/eV) at V=0 and at random V (sigma 0.5 eV)")
rng = np.random.default_rng(1)
for name, tb in (("propane-like", core.alkane(3)), ("hexane-like", core.alkane(6)), ("octane-like", core.alkane(8))):
    mu = exact_info(tb)[2]; Vr = [0.5 * (lambda m: (m + m.T) / 2)(rng.normal(size=(d, d))) for d in tb.dims]; sb = [(i, np.eye(d)) for i, d in enumerate(tb.dims)]; J = tb.coulomb(); out = []
    for st in ("sqrt", "bare"):
        for T in (1, 2):
            f = BZfun(tb, T, mu, start=st); w0 = np.linalg.eigvalsh(hess(tb, f, tb.zeroV(), sb)[0]); Hr = hess(tb, f, Vr, sb)[0]; wr = np.linalg.eigvalsh(Hr)
            out.append("%s T=%d: %+.1e / %+.1e (chi J max %+.4f)" % (st, T, w0.max(), wr.max(), np.linalg.eigvals(Hr @ J).real.max()))
    print("   %-13s " % name + " | ".join(out))
print("D. pi chain (mu = on-site energy), bare start: finite odd clusters have a level at mu")
for n in (8, 12):
    tb = core.chain(n); Eex = core.Exact(tb).band(tb.zeroV())[0]; b = MBZ.from_tb(tb, 0.0, start="bare", c=3.0); out = []
    for T in (1, 2, 3, 4):
        try:
            a = SCC(BZfun(tb, T, 0.0, start="bare", c=3.0), None).polarizability()[0][2, 2] * KE
            out.append("T=%d E-Eex %+.3f N(mu=+0.2)-N %+.3f alpha %.1f" % (T, b.energy(None, T) - Eex, b.npop(None, T, 0.2).sum() - n, a))
        except Exception as e: out.append("T=%d failed (%s)" % (T, type(e).__name__))
    print("   n=%d exact alpha %.1f | " % (n, SCC(core.Exact(tb), None).polarizability()[0][2, 2] * KE) + " | ".join(out))
