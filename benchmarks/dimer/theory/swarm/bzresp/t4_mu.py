"""Task 4: chemical potential.  N_T(mu) across the gap, compressibility, energy flatness, canonical mu, a one-node 'balance' rule, size consistency."""
import numpy as np, time
from lib import *
np.set_printoptions(precision=4, suppress=True, linewidth=220)
mols = [("water-like", core.water()), ("ethylene-like", core.ethylene()), ("propane-like", core.alkane(3)), ("hexane-like", core.alkane(6)), ("dodecane-like", core.alkane(12)),
        ("pi chain 12", core.chain(12)), ("pi chain 24", core.chain(24))]
print("A. fixed mu scanned through the exact gap (x = (mu-HOMO)/gap).  dN = N_T(mu) - N (e), dE = E_T(mu) - E_exact (eV), kappa = dN/dmu (e/eV)")
for name, tb in mols:
    ho, lu, mid = exact_info(tb); Eex = core.Exact(tb).band(tb.zeroV())[0]; N = tb.nval.sum(); b = MBZ.from_tb(tb, mid)
    pin = core.Pinch(tb); h = 1e-3
    kp = 2 * (pin.omega(tb.zeroV(), mid + h, range(tb.na))[1] - pin.omega(tb.zeroV(), mid - h, range(tb.na))[1]) / (2 * h)
    print("%s  HOMO %.2f LUMO %.2f  (atom pinch at its own canonical mu: kappa %.3f e/eV)" % (name, ho, lu, kp))
    xs = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)
    for T in (0, 1, 2, 3):
        dN = []; dE = []
        for x in xs:
            m = ho + x * (lu - ho); r = b.run(None, T, m); dN.append(sum(2 * np.trace(p) for p in r["PE"]) - N); dE.append(r["E"] - Eex)
        kap = (b.npop(None, T, mid + h).sum() - b.npop(None, T, mid - h).sum()) / (2 * h)
        try:
            mc = b.canonical_mu(None, T, ho + 0.02 * (lu - ho), lu - 0.02 * (lu - ho)); can = "mu_can x=%.3f dE %+.5f" % ((mc - ho) / (lu - ho), b.energy(None, T, mc) - Eex)
        except ValueError: can = "no N_T(mu)=N root inside the gap"
        try:
            mb = mu_balance(tb, T, ho + 1e-3, lu - 1e-3); rb = b.run(None, T, mb); bal = "mu_bal x=%.3f dN %+.5f dE %+.5f" % ((mb - ho) / (lu - ho), sum(2 * np.trace(p) for p in rb["PE"]) - N, rb["E"] - Eex)
        except ValueError: bal = "no balance root"
        print("   T=%d dN(x=.1 .25 .4 .5 .6 .75 .9) %s  kappa(mid) %+.5f | dE(mid) %+.5f spread %.5f | %s | %s" % (T, " ".join("%+.4f" % v for v in dN), kap, dE[3], max(dE) - min(dE), can, bal))
print("\nB. size consistency without any coupling (bare): E(A+B) - E(A) - E(B) (meV) and charge moved onto A (e), for three mu policies")
print("   fixed: one common mu in the common gap (additive by construction; N error = sum of fragment dN)")
print("   can  : canonical mu, shared for A+B, separately for A and for B")
print("   bal  : one-node balance mu, shared for A+B, separately for A and for B")
hexa = core.alkane(6); ch = core.chain(12)
hoA, luA, midA = exact_info(hexa)
pairs = [("water + HF", core.water(), core.hf(), 0.0), ("hexane + pi chain 12 (chain levels shifted to the hexane mid-gap + 2 eV)", hexa, ch, midA + 2.0),
         ("hexane + ethylene", hexa, core.ethylene(), 0.0), ("dodecane + hexane", core.alkane(12), hexa, 0.0)]
for name, A, B0, eB in pairs:
    B = shifted(B0, eB); AB = combine(A, B, [0, 0, 50.0])
    gA, gB = exact_info(A), exact_info(B); lo, hi = max(gA[0], gB[0]), min(gA[1], gB[1]); mu0 = 0.5 * (lo + hi)
    print("%s: common gap [%.2f, %.2f]" % (name, lo, hi))
    nA = A.na
    pin = [core.Pinch(m).band(m.zeroV()) for m in (AB, A, B)]
    print("   atom pinch (canonical): dE %+.1f meV   charge moved onto A %+.4f e" % (1e3 * (pin[0][0] - pin[1][0] - pin[2][0]), sum(2 * np.trace(p) for p in pin[0][1][:nA]) - A.nval.sum()))
    for T in (0, 1, 2, 3):
        bs = [MBZ.from_tb(m, mu0) for m in (AB, A, B)]; out = []
        rA = bs[1].run(None, T, mu0); rB = bs[2].run(None, T, mu0)
        out.append("fixed: dN_A %+.5f dN_B %+.5f" % (sum(2 * np.trace(p) for p in rA["PE"]) - A.nval.sum(), sum(2 * np.trace(p) for p in rB["PE"]) - B.nval.sum()))
        for pol in ("can", "bal"):
            try:
                if pol == "can": mus = [b.canonical_mu(None, T, lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo)) for b in bs]
                else: mus = [mu_balance(m, T, lo + 1e-3, hi - 1e-3) for m in (AB, A, B)]
                rs = [b.run(None, T, m) for b, m in zip(bs, mus)]
                out.append("%s: dE %+.3f meV, moved %+.5f e (mu_AB %.2f mu_A %.2f mu_B %.2f)" % (pol, 1e3 * (rs[0]["E"] - rs[1]["E"] - rs[2]["E"]), sum(2 * np.trace(p) for p in rs[0]["PE"][:nA]) - sum(2 * np.trace(p) for p in rs[1]["PE"]), *mus))
            except ValueError: out.append("%s: no root in the common gap" % pol)
        print("   BZ T=%d  " % T + " | ".join(out))
import importlib.util, os
spec = importlib.util.spec_from_file_location("deloc_lib", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deloc", "lib.py"))
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)
print("\nC. does a better closure restore the plateau at small T?  N_T(mu) - N at x = 0.25, 0.4 of the gap and kappa(mid) per atom")
print("   pi chain 24 (scalar code of swarm/deloc; 'alt' = alternation-aware closure TERM=4, 'hom' = homogeneous):")
tb = core.chain(24); H = tb.H(); ho, lu, mid = exact_info(tb); n = 24
for term, lab in ((1, "hom"), (4, "alt")):
    for T in (0, 1, 2, 4):
        dl.TERM = term
        def dN(m, h=1e-3): return -(dl.energy(H, nel=n, mu=m + h, T=T, loops=None, ny=96, c=3.0) - dl.energy(H, nel=n, mu=m - h, T=T, loops=None, ny=96, c=3.0)) / (2 * h)
        k = (dN(mid + 0.02) - dN(mid - 0.02)) / 0.04 / n
        print("      %s T=%d  dN(x=.25) %+.4f  dN(x=.4) %+.4f  kappa/atom %+.5f   E-E_exact(mid) %+.4f" % (lab, T, dN(ho + 0.25 * (lu - ho)), dN(ho + 0.4 * (lu - ho)), k, dl.energy(H, nel=n, mu=mid, T=T, loops=None, ny=96, c=3.0) - dl.exact(H)[0]))
dl.TERM = 1
print("   dodecane-like, start = 'bare' + sweeps (bare-start T=1 is a closed form per bond: neighbours enter as bare atoms):")
tb = core.alkane(12); ho, lu, mid = exact_info(tb); Eex = core.Exact(tb).band(tb.zeroV())[0]; N = tb.nval.sum()
for st in ("sqrt", "bare"):
    b = MBZ.from_tb(tb, mid, start=st)
    for T in (1, 2, 3):
        f = lambda x: b.npop(None, T, ho + x * (lu - ho)).sum() - N
        print("      %s T=%d  dN(x=.25) %+.5f  dN(x=.5) %+.5f  dN(x=.75) %+.5f   E-E_exact(mid) %+.4f" % (st, T, f(0.25), f(0.5), f(0.75), b.energy(None, T) - Eex))
