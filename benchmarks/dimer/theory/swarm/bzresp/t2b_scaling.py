"""Task 2b: chain-length scaling of the polarisability.  A: one-orbital dimerised (pi) chain; B: all-trans alkanes (sp)."""
import numpy as np, time, sys, importlib.util, os
from lib import *
np.set_printoptions(precision=4, suppress=True, linewidth=220)
spec = importlib.util.spec_from_file_location("deloc_lib", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deloc", "lib.py"))
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
def azz(f, J):
    return SCC(f, J).polarizability()[0][2, 2] * KE
def alt_alpha(tb, T, h=5e-3):
    """deloc period-2 ('alternation-aware', TERM=4) closure, scalar code of swarm/deloc, finite field on the energy"""
    dl.TERM = 4; z = tb.pos[:, 2]; H = tb.H()
    e = [dl.energy(H + np.diag(s * h * z), mu=0.0, T=T, loops=None, ny=96, c=3.0) for s in (-1, 0, 1)]
    dl.TERM = 1
    return -(e[0] + e[2] - 2 * e[1]) / h ** 2 * KE
which = sys.argv[1] if len(sys.argv) > 1 else "AB"
if "A" in which:
    print("A. one-orbital dimerised chain (t1=-3.0, t2=-2.4 eV, mu=0), alpha_zz in A^3; exponent = d ln(alpha)/d ln(n) between the last two sizes")
    ns = [2, 4, 6, 8, 12, 16, 24]; Ts = (0, 1, 2, 4, 8)
    tab = {}; nerr = {}
    for n in ns:
        tb = core.chain(n); J = tb.coulomb()
        for lab, Jm in (("bare", None), ("scc", J)):
            tab.setdefault("exact " + lab, []).append(azz(core.Exact(tb), Jm))
            tab.setdefault("pinch " + lab, []).append(azz(core.Pinch(tb), Jm))
            for T in Ts:
                tab.setdefault("BZ hom T=%d %s" % (T, lab), []).append(azz(BZfun(tb, T, 0.0, c=3.0), Jm))
                if lab == "bare": tab.setdefault("BZ hom T=%d PG bare" % T, []).append(azz(BZfun(tb, T, 0.0, key="PG", c=3.0), Jm))
        for T in (0, 2, 4): tab.setdefault("BZ alt T=%d bare" % T, []).append(alt_alpha(tb, T))
    print("   n                   " + "".join("%10d" % n for n in ns) + "   exponent")
    for k in sorted(tab, key=lambda s: (s.split()[-1], s)):
        v = tab[k]; print("   %-20s" % k + "".join("%10.3f" % x for x in v) + "   %.2f" % (np.log(v[-1] / v[-2]) / np.log(ns[-1] / ns[-2])))
    print("   compressibility dN/dmu per atom at mu=0 (exact: 0), n=24:  " + "  ".join("T=%d %.5f" % (T, (lambda b: (b.npop(None, T, 1e-3).sum() - b.npop(None, T, -1e-3).sum()) / 2e-3 / 24)(MBZ.from_tb(core.chain(24), 0.0, c=3.0))) for T in Ts) + "   (pinch 0.2664)")
if "B" in which:
    print("B. all-trans alkanes C_nH_2n+2 (sp toy model), bare, fixed mid-gap mu: alpha zz / iso (A^3), E error (eV), N error (e), max charge error (e)")
    for n in (1, 2, 3, 4, 6, 8, 12):
        tb = core.alkane(n); mu = exact_info(tb)[2]; t0 = time.time()
        funs = [("exact", core.Exact(tb)), ("pinch", core.Pinch(tb))] + [("BZ T=%d" % T, BZfun(tb, T, mu)) for T in (0, 1, 2, 3)] + [("T=1 PG", BZfun(tb, 1, mu, key="PG"))] + [("bare-start T=%d" % T, BZfun(tb, T, mu, start="bare")) for T in (0, 1, 2)]
        out = []
        for fn, f in funs:
            a, p, q, E = SCC(f, None).polarizability(); out.append((a[2, 2] * KE, np.trace(a) / 3 * KE, E, q))
        print("   n=%2d " % n + " | ".join("%s %8.3f %8.3f" % (fn, o[0], o[1]) for (fn, _), o in zip(funs, out)))
        print("         dE: " + " ".join("%s %+.4f" % (fn, o[2] - out[0][2]) for (fn, _), o in zip(funs[1:], out[1:])) + "   N-err: " + " ".join("%+.4f" % (-o[3].sum()) for o in out[1:]) + "   max|dq|: " + " ".join("%.4f" % np.abs(o[3] - out[0][3]).max() for o in out[1:]) + "  (%.0fs)" % (time.time() - t0))
if "C" in which:
    print("C. long alkanes, bare, fixed mid-gap mu: alpha_zz (A^3) exact | BZ T=1 | T=2 | T=3 ;  kappa_T = dN/dmu per atom (e/eV; exact 0) ; cubic estimate 14.4*kappa_atom*sum_i (z_i-zbar)^2")
    for n in (8, 12, 16, 24):
        tb = core.alkane(n); mu = exact_info(tb)[2]; t0 = time.time(); z = tb.pos[:, 2] - tb.pos[:, 2].mean()
        a = [SCC(core.Exact(tb), None).polarizability()[0][2, 2] * KE]; kap = []
        for T in (1, 2, 3):
            a.append(SCC(BZfun(tb, T, mu), None).polarizability()[0][2, 2] * KE)
            b = MBZ.from_tb(tb, mu); h = 1e-2
            kap.append((b.npop(None, T, mu + h) - b.npop(None, T, mu - h)) / (2 * h))
        print("   n=%2d  alpha_zz %8.3f | %8.3f | %8.3f | %8.3f    err %+.3f %+.3f %+.4f   kappa/atom %+.2e %+.2e %+.2e   14.4*sum kappa_i z_i^2: %+.3f %+.3f %+.4f  (%.0fs)" % (n, *a, *[x - a[0] for x in a[1:]], *[k.sum() / tb.na for k in kap], *[KE * (k * z * z).sum() for k in kap], time.time() - t0))
