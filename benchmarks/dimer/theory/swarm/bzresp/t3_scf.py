"""Task 3: is the coupled (BZ + positive-definite Coulomb) problem well posed?  concavity, uniqueness/stability, Newton counts, envelope/forces."""
import numpy as np, time, sys
from lib import *
np.set_printoptions(precision=4, suppress=True, linewidth=220)
which = sys.argv[1] if len(sys.argv) > 1 else ("ABCD" if __name__ == "__main__" else "")
def comps(tb):
    """orthonormal basis of all symmetric on-site matrix perturbations"""
    out = []
    for i, d in enumerate(tb.dims):
        for p in range(d):
            for q in range(p, d):
                m = np.zeros((d, d)); m[p, q] = m[q, p] = 1.0 if p == q else np.sqrt(0.5); out.append((i, m))
    return out
def hess(tb, fun, V0, basis, h=2e-3):
    """Hessian of E_band in the given on-site basis, by central differences of the analytic gradient (2 P)."""
    n = len(basis); Hm = np.zeros((n, n))
    def grad(V):
        P = fun.band(V)[1]; return np.array([2 * np.sum(P[i] * m) for i, m in basis])
    for k, (i, m) in enumerate(basis):
        Vp = [v + h * m if a == i else v for a, v in enumerate(V0)]; Vm = [v - h * m if a == i else v for a, v in enumerate(V0)]
        Hm[:, k] = (grad(Vp) - grad(Vm)) / (2 * h)
    return 0.5 * (Hm + Hm.T), np.abs(Hm - Hm.T).max()
mols = [("water-like", core.water()), ("ethylene-like", core.ethylene()), ("propane-like", core.alkane(3)), ("hexane-like", core.alkane(6)), ("pi chain 12", core.chain(12))]
if "A" in which:
    print("A. concavity of E_T in the on-site potentials at fixed mid-gap mu.  Eigenvalues of d2E/dV dV (e/eV); concave <=> max <= 0")
    print("   'scalar' = one potential per atom (chi = dn/dv);  'matrix' = all symmetric on-site components.  V0 = 0 and V0 = random symmetric blocks (sigma 0.5 eV)")
    rng = np.random.default_rng(1)
    for name, tb in mols:
        mu = exact_info(tb)[2]; J = tb.coulomb()
        Vr = [0.5 * (lambda m: (m + m.T) / 2)(rng.normal(size=(d, d))) for d in tb.dims]
        sb = [(i, np.eye(d)) for i, d in enumerate(tb.dims)]; mb = comps(tb)
        print("%s (%d atoms, %d on-site components)" % (name, tb.na, len(mb)))
        for fn, f in [("exact", core.Exact(tb)), ("pinch(mu fixed)", None)] + [("BZ T=%d" % T, BZfun(tb, T, mu)) for T in (0, 1, 2)]:
            if f is None: continue
            out = []
            for lab, V0 in (("V=0", tb.zeroV()), ("V=rand", Vr)):
                Hs, asym = hess(tb, f, V0, sb); ws = np.linalg.eigvalsh(Hs)
                if tb.na <= 11 or lab == "V=0":
                    Hm, asym2 = hess(tb, f, V0, mb); wm = np.linalg.eigvalsh(Hm); mm = "matrix max %+.4f (#pos %d)" % (wm.max(), (wm > 1e-6).sum())
                else: mm = ""
                # SCC stability: Hessian of the stationary functional E(dn) is J chi J - J ; must be negative definite
                wj = np.linalg.eigvalsh(J @ Hs @ J - J); ev = np.linalg.eigvals(Hs @ J).real
                out.append("%s: scalar min %+.4f max %+.5f (#pos %d) %s | max Re eig(chi J) %+.4f, max eig(J chi J - J) %+.3f eV" % (lab, ws.min(), ws.max(), (ws > 1e-6).sum(), mm, ev.max(), wj.max()))
            print("   %-9s " % fn + "\n             ".join(out))
if "B" in which:
    print("\nB. SCC solutions: Newton from dn=0 and from 5 random starts (sigma 0.3 e): number of iterations, spread of the converged charges and energies")
    rng = np.random.default_rng(2)
    for name, tb in mols[:3] + [("butane-like", core.alkane(4)), ("pi chain 12", core.chain(12))]:
        mu = exact_info(tb)[2]; J = tb.coulomb()
        for fn, f in [("exact", core.Exact(tb))] + [("BZ T=%d" % T, BZfun(tb, T, mu)) for T in (0, 1, 2)]:
            s = SCC(f, J); t0 = time.time(); sols = []; its = []; fails = 0; rng = np.random.default_rng(2)   # same starts for every functional
            for k in range(6):
                g = np.zeros(tb.na) if k == 0 else 0.3 * rng.normal(size=tb.na)
                s.Jm = None
                try:
                    E, P, dn = s.solve(guess=g, maxit=12 if fn == 'BZ T=0' else 30)
                    if s.hist[-1] < 1e-9: sols.append(np.r_[E, dn]); its.append(s.nit)
                    else: fails += 1
                except Exception as e: fails += 1
            sols = np.array(sols)
            hist0 = None; s.Jm = None; s.solve(maxit=12); hist0 = s.hist
            print("   %-13s %-7s converged %d/6 (fail %d), iterations %s, spread of solutions: dn %.1e, E %.1e eV | residual history from dn=0 (full Newton): %s  (%.0fs)" % (name, fn, len(sols), fails, its, np.ptp(sols[:, 1:], axis=0).max() if len(sols) else np.nan, np.ptp(sols[:, 0]) if len(sols) else np.nan, " ".join("%.1e" % x for x in hist0[:6]), time.time() - t0))
if "C" in which:
    print("\nC. how many steps are needed: energy error (eV) and max charge error (e) vs converged SCC after k steps from dn = 0, zero field and field 0.5 V/A along z")
    print("   'N' full Newton (Jacobian at each step);  'N0' Jacobian of dn=0, zero field, reused (one linear solve per step)")
    for name, tb in mols[:4]:
        mu = exact_info(tb)[2]; J = tb.coulomb()
        for fn, f in [("exact", core.Exact(tb))] + [("BZ T=%d" % T, BZfun(tb, T, mu)) for T in (1, 2)]:
            s = SCC(f, J); J0 = s.jac(np.zeros(tb.na))
            for lab, Vext in (("F=0", tb.zeroV()), ("F=0.5", tb.fieldV([0, 0, 0.5]))):
                s.Jm = None; Ec, Pc, dnc = s.solve(Vext)
                for mode in ("N", "N0"):
                    dn = np.zeros(tb.na); out = []
                    for k in range(4):
                        E, P = s.out(dn, Vext); out.append("%d: dE %+.1e dq %.1e" % (k, E - Ec, np.abs(dn - dnc).max()))
                        r = s.pops(P) - tb.nval - dn
                        dn = dn - np.linalg.solve(J0 if mode == "N0" else s.jac(dn, Vext), r)
                    print("   %-13s %-7s %-6s %-3s %s" % (name, fn, lab, mode, " | ".join(out)))
if "D" in which:
    print("\nD. envelope and force consistency of the SCC energy.  'PE' = charges are (1/2) dE_T/dV;  'PG' = charges from the local Green's function")
    print("   dE/dF: finite difference of the converged SCC energy vs -dipole of the converged density;   dE/dR: finite difference of the converged energy vs")
    print("   derivative at frozen charges (stationary functional, Coulomb matrix and hoppings moved).  Units eV/(V/A) = e*A and eV/A.")
    def sym(tb): return ["C" if d > 1 else "H" for d in tb.dims]
    cases = [("water-like", ["O", "H", "H"], core.water().pos, 1, [0.3, 0, 0.9]), ("propane-like", sym(core.alkane(3)), core.alkane(3).pos, 1, [0.6, 0, 0.8]),
             ("hexane-like", sym(core.alkane(6)), core.alkane(6).pos, 2, [0.6, 0, 0.8])]
    for name, sy, pos, atom, dvec in cases:
        dvec = np.array(dvec) / np.linalg.norm(dvec); tb0 = core.molecule(sy, pos); mu = exact_info(tb0)[2]
        for T in (0, 1, 2):
            if name != "water-like" and T == 0: continue
            for key in ("PE", "PG"):
                mk = lambda tb: SCC(BZfun(tb, T, mu, key=key), tb.coulomb())
                s = mk(tb0); E0, P0, dn0 = s.solve(tb0.fieldV([0, 0, 0.3])); h = 1e-3
                Ep = s.solve(tb0.fieldV([0, 0, 0.3 + h]), dn0)[0]; Em = s.solve(tb0.fieldV([0, 0, 0.3 - h]), dn0)[0]
                dF = (Ep - Em) / (2 * h); dip = tb0.dipole(P0)[2] - (tb0.nval @ tb0.pos[:, 2])   # dE/dF = sum n_i z_i + dipole operator part = -(dipole - core part)
                # geometry
                s0 = mk(tb0); s0.Jm = None; E0, P0, dn0 = s0.solve(); tot = []; part = []
                for sg in (1, -1):
                    p2 = pos.copy(); p2[atom] += sg * h * dvec; tb2 = core.molecule(sy, p2); s2 = mk(tb2)
                    tot.append(s2.solve(guess=dn0)[0]); part.append(s2.out(dn0)[0])
                print("   %-13s T=%d %s  dE/dF %+.7f  -dip %+.7f  (diff %+.1e)   dE/dR total %+.6f  frozen-charge %+.6f  (diff %+.1e eV/A)" % (name, T, key, dF, -dip, dF + dip, (tot[0] - tot[1]) / (2 * h), (part[0] - part[1]) / (2 * h), (tot[0] - tot[1] - part[0] + part[1]) / (2 * h)))
