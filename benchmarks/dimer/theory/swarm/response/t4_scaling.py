"""Length scaling of the polarisability and charge transfer between separated molecules."""
import numpy as np, time
from core import *
np.set_printoptions(precision=4, suppress=True, linewidth=200)
def azz(f, J):
    return SCC(f, J).polarizability()[0][2, 2] * KE
def omega2(H, mu):
    """pinch + second-order block-pair correction (pinch_check2), one-orbital atoms, per spin."""
    X = H - mu * np.eye(len(H)); M = X @ X; s = np.sqrt(np.diag(M))
    off = M - np.diag(np.diag(M))
    l2 = (off ** 2 / (2 * np.outer(s, s) * (s[:, None] + s[None]))).sum() / 2
    return 0.5 * np.trace(X) - 0.5 * (s.sum() - l2)
print("A. one-orbital dimerised chain (t1=-3.0, t2=-2.4 eV), alpha_zz in A^3; exponent = d ln(alpha)/d ln(n) between the last two sizes")
ns = [2, 4, 6, 8, 12, 16, 24]
tab = {k: [] for k in ("exact bare", "pinch bare", "bond bare", "pinch+pair bare", "exact scc", "pinch scc", "bond scc")}
comp = []
for n in ns:
    tb = chain(n); J = tb.coulomb(); z = tb.pos[:, 2]
    tab["exact bare"].append(azz(Exact(tb), None)); tab["pinch bare"].append(azz(Pinch(tb), None)); tab["bond bare"].append(azz(BondPinch(tb, eta=1e-3), None))
    tab["exact scc"].append(azz(Exact(tb), J)); tab["pinch scc"].append(azz(Pinch(tb), J)); tab["bond scc"].append(azz(BondPinch(tb, eta=1e-3), J))
    H = tb.H(); h = 1e-3
    e2 = lambda F, mu=0.0: 2 * omega2(H + np.diag(F * z), mu)
    tab["pinch+pair bare"].append(-(e2(h) - 2 * e2(0) + e2(-h)) / h ** 2 * KE)
    comp.append((-(e2(0, h) - 2 * e2(0) + e2(0, -h)) / h ** 2 / n, -2 * sum(Pinch(tb).omega(tb.zeroV(), m, range(n))[0] * c for m, c in ((h, 1), (0, -2), (-h, 1))) / h ** 2 / n))
print("   n            " + "".join("%10d" % n for n in ns) + "   exponent")
for k, v in tab.items():
    print("   %-16s" % k + "".join("%10.3f" % x for x in v) + "   %.2f" % (np.log(v[-1] / v[-2]) / np.log(ns[-1] / ns[-2])))
print("   compressibility dN/dmu per atom at mid-gap (exact: 0):  pinch+pair " + " ".join("%.4f" % c[0] for c in comp) + " | pinch " + " ".join("%.4f" % c[1] for c in comp))
print("   energies per atom, n=24: exact %.4f pinch %.4f bond %.4f" % tuple(f.band(chain(24).zeroV())[0] / 24 for f in (Exact(chain(24)), Pinch(chain(24)), BondPinch(chain(24), eta=1e-3))))

print("B. all-trans alkanes C_nH_2n+2 (sp toy model), alpha along the chain (zz) and isotropic, bare, A^3")
print("   n   exact zz/iso      pinch zz/iso        bond zz/iso      E exact     E pinch     E bond     max|q-q_exact| pinch / bond")
for n in (1, 2, 3, 4, 6, 8):
    tb = alkane(n); out = []; t0 = time.time()
    for f in (Exact(tb), Pinch(tb), BondPinch(tb)):
        a, p, q, E = SCC(f, None).polarizability(); out.append((a[2, 2] * KE, np.trace(a) / 3 * KE, E, q))
    print("   %d  %7.3f %7.3f   %8.3f %8.3f   %7.3f %7.3f   %10.3f %10.3f %10.3f   %.3f / %.3f   (%.0fs)" % (n, out[0][0], out[0][1], out[1][0], out[1][1], out[2][0], out[2][1], out[0][2], out[1][2], out[2][2], np.abs(out[1][3] - out[0][3]).max(), np.abs(out[2][3] - out[0][3]).max(), time.time() - t0))

print("C. two separated molecules (water-like + HF-like, no hopping between them), scc with Gaussian-charge Coulomb incl. self-energy")
print("   R(A)   net charge on water: exact | pinch shared mu | pinch per-fragment mu | bond     alpha_RR (A^3): exact | pinch shared | pinch frag | bond     sum of monomers (exact)")
def pair(R):
    w, f = water(), hf()
    sym = ["O", "H", "H", "F", "H"]
    pos = np.r_[w.pos, f.pos + np.array([0, 0, R])]
    return molecule(sym, pos)
mono = sum(azz(Exact(m), m.coulomb()) for m in (water(), hf()))
for R in (4.0, 6.0, 10.0, 20.0, 50.0, 200.0):
    tb = pair(R); J = tb.coulomb(); row = []
    for f in (Exact(tb), Pinch(tb), Pinch(tb, frag=True), BondPinch(tb)):
        a, p, q, E = SCC(f, J).polarizability(); row.append((q[:3].sum(), a[2, 2] * KE))
    print("   %5.0f   %+.4f | %+.4f | %+.4f | %+.4f        %8.3f | %10.3f | %8.3f | %8.3f     %.3f" % (R, *[r[0] for r in row], *[r[1] for r in row], mono))
print("   same without any Coulomb (bare), R=50: net charge on water exact/pinch shared: ", end="")
tb = pair(50.0)
for f in (Exact(tb), Pinch(tb)):
    print("%+.4f" % SCC(f, None).polarizability()[2][:3].sum(), end="  ")
print()
print("D. review Test 1 with Coulomb: two one-orbital dimers (bA=bB=3 eV, offset d=1.5 eV, U=8 eV), separation R along z")
print("   R     x(pinch shared)  x(exact)  x(bond)   alpha_zz pinch shared | exact | bond | pinch per-fragment    min eigenvalue of constrained Hessian (pinch, eV)")
for R in (5.0, 10.0, 20.0, 40.0, 80.0):
    pos = np.array([[0, 0, 0], [0, 0, 1.4], [0, 0, R], [0, 0, R + 1.4]])
    tb = TB(pos, [[[1.5]], [[1.5]], [[0.0]], [[0.0]]], {(0, 1): [[-3.0]], (2, 3): [[-3.0]]}, [1, 1, 1, 1], None, [8.0] * 4); J = tb.coulomb()
    res = []
    for f in (Pinch(tb), Exact(tb), BondPinch(tb, eta=1e-3), Pinch(tb, frag=True)):
        a, p, q, E = SCC(f, J).polarizability(); res.append((-(q[0] + q[1]) / 2, a[2, 2] * KE))
    _, P, dn = SCC(Pinch(tb), J).solve(); n = np.array([p[0, 0] for p in P])
    hard = np.diag(3.0 / (4 * (n * (1 - n)) ** 1.5) / 2) + J     # d2E/dn2 with n both spins: f''/2 per electron^2
    Q = np.linalg.qr(np.c_[np.ones(4), np.eye(4)[:, :3]])[0][:, 1:]
    print("   %4.0f   %+.4f        %+.4f   %+.4f     %10.2f | %7.3f | %7.3f | %7.3f        %.3f" % (R, res[0][0], res[1][0], res[2][0], res[0][1], res[1][1], res[2][1], res[3][1], np.linalg.eigvalsh(Q.T @ hard @ Q).min()))
