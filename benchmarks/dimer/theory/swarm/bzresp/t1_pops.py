"""Task 1: populations and on-site density-matrix blocks of BZ(T) vs exact and vs the atom pinch (bare, fixed mid-gap mu).
PE = (1/2) dE_T/dV (total derivative), PG = imaginary-axis integral of the local Green's function built from the incoming messages."""
import numpy as np
from lib import *
np.set_printoptions(precision=4, suppress=True, linewidth=220)
def stats(tb, P, Pex):
    heavy = [i for i in range(tb.na) if tb.dims[i] > 1]
    dq = max(abs(2 * np.trace(P[i]) - 2 * np.trace(Pex[i])) for i in range(tb.na))
    dsp = max([np.abs(4 * core.DSP * (P[i][0, 1:] - Pex[i][0, 1:])).max() for i in heavy] or [0])     # atomic dipole, e*A
    dpp = max([np.abs(2 * (P[i][1:, 1:] - Pex[i][1:, 1:])).max() for i in heavy] or [0])
    ev = np.concatenate([np.linalg.eigvalsh(p) for p in P])
    return dq, dsp, dpp, ev.min(), ev.max()
mols = [("HF-like", core.hf()), ("water-like", core.water()), ("ethylene-like", core.ethylene()), ("propane-like", core.alkane(3)), ("butane-like", core.alkane(4)),
        ("octane-like", core.alkane(8)), ("pi chain 8", core.chain(8)), ("pi chain 16", core.chain(16))]
print("columns: E-E_exact (eV) | N error (e) | max |dq| per atom (e) | max |d atomic dipole| (e*A) | max |d(2 P_pp)| | eigenvalue range of P (must be in [0,1])")
for name, tb in mols:
    ho, lu, mu = exact_info(tb); Eex, Pex = core.Exact(tb).band(tb.zeroV()); N = tb.nval.sum()
    heavy = [i for i in range(tb.na) if tb.dims[i] > 1][:3]
    print("\n%s  (HOMO %.2f LUMO %.2f mu %.2f; q(heavy) exact %s)" % (name, ho, lu, mu, np.array([tb.nval[i] - 2 * np.trace(Pex[i]) for i in heavy])))
    pf = core.Pinch(tb); Ep, Pp = pf.band(tb.zeroV())
    print("   %-12s %+9.4f | %+.4f | %.4f | %.4f | %.4f | [%.3f, %.3f]   q(heavy) %s" % ("pinch", Ep - Eex, sum(2 * np.trace(p) for p in Pp) - N, *stats(tb, Pp, Pex), np.array([tb.nval[i] - 2 * np.trace(Pp[i]) for i in heavy])))
    b = MBZ.from_tb(tb, mu)
    for T in (0, 1, 2, 3, None):
        r = b.run(None, T)
        for key in ("PE", "PG"):
            if T is None and key == "PG": continue
            P = r[key]
            print("   %-12s %+9.4f | %+.4f | %.4f | %.4f | %.4f | [%.3f, %.3f]   q(heavy) %s" % ("BZ T=%s %s" % ("inf" if T is None else T, key), r["E"] - Eex, sum(2 * np.trace(p) for p in P) - N, *stats(tb, P, Pex), np.array([tb.nval[i] - 2 * np.trace(P[i]) for i in heavy])))
        if T is not None: print("   %-12s max|PE-PG| %.4f" % ("", max(np.abs(p - q).max() for p, q in zip(r["PE"], r["PG"]))))
# one-sided exactness: E_T is exact as soon as, on every bond, ONE of the two messages is converged
print("\none-sided lemma check: smallest T with |E_T - E_exact| < 1e-7, vs floor((L-1)/2) and L-1 (L = graph diameter in bonds)")
import itertools
def diam(tb):
    adj = {i: tb.nbr[i] for i in range(tb.na)}; best = 0
    for s in range(tb.na):
        d = {s: 0}; q = [s]
        while q:
            u = q.pop(0)
            for v in adj[u]:
                if v not in d: d[v] = d[u] + 1; q.append(v)
        best = max(best, max(d.values()))
    return best
for name, tb in mols:
    ho, lu, mu = exact_info(tb); Eex = core.Exact(tb).band(tb.zeroV())[0]; b = MBZ.from_tb(tb, mu); Pex = core.Exact(tb).band(tb.zeroV())[1]
    TE = next(T for T in range(40) if abs(b.energy(None, T) - Eex) < 1e-7)
    TG = next(T for T in range(40) if max(np.abs(p - q).max() for p, q in zip(b.run(None, T)["PG"], Pex)) < 1e-7)
    L = diam(tb)
    print("   %-14s diameter %2d   T_exact(E, PE) %2d  [floor((L-1)/2) = %d]   T_exact(PG) %2d  [L-1 = %d]" % (name, L, TE, (L - 1) // 2, TG, L - 1))
