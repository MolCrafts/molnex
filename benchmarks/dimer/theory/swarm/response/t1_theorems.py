"""Numerical checks of the theorems (T1-T7) and of the external-review claims (a)-(d)."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar, brentq
from core import *
rng = np.random.default_rng(0)
print("== T1 joint concavity of Omega_loc(eps,h,mu) and of the canonical F_N(eps,h); matrix-valued eps")
def rand_tb(scale=1.0):
    dims = [4, 1, 4, 1, 1]; eps = []
    for d in dims:
        A = rng.normal(size=(d, d)); eps.append((A + A.T) / 2 * scale)
    bonds = [(0, 1), (0, 2), (2, 3), (2, 4), (0, 4)]
    hop = {b: rng.normal(size=(dims[b[0]], dims[b[1]])) for b in bonds}
    return TB(np.zeros((5, 3)), eps, hop, [4, 1, 4, 1, 2])
def mix(a, b, t):
    return TB(a.pos, [t * x + (1 - t) * y for x, y in zip(a.eps, b.eps)], {k: t * a.hop[k] + (1 - t) * b.hop[k] for k in a.bonds}, a.nval)
worstO = worstF = worstE = np.inf
for _ in range(300):
    a, b = rand_tb(), rand_tb(); m = mix(a, b, 0.5); mu = rng.normal(size=3)
    Om = lambda tb, mu: Pinch(tb).omega(tb.zeroV(), mu, range(tb.na))[0]
    worstO = min(worstO, Om(m, (mu[0] + mu[1]) / 2) - 0.5 * (Om(a, mu[0]) + Om(b, mu[1])))
    F = lambda tb: Pinch(tb).band(tb.zeroV())[0]
    worstF = min(worstF, F(m) - 0.5 * (F(a) + F(b)))
    worstE = min(worstE, Exact(m).band(m.zeroV())[0] - F(m))
print("   min[Omega(mid) - mean Omega] = %.3e (>=0 means concave);  min[F(mid) - mean F] = %.3e;  min[E_exact - F_loc] = %.3e" % (worstO, worstF, worstE))

print("== T2 populations: eigenvalues of P_i in [0,1], sum_i Tr P_i = N/2 at the canonical mu")
lo, hi, dN = 1, 0, 0
for _ in range(300):
    a = rand_tb(); f = Pinch(a); E, P = f.band(a.zeroV())
    ev = np.concatenate([np.linalg.eigvalsh(p) for p in P]); lo, hi = min(lo, ev.min()), max(hi, ev.max())
    dN = max(dN, abs(2 * sum(np.trace(p) for p in P) - a.nval.sum()))
print("   min eig %.4f  max eig %.4f  max |N error| %.1e" % (lo, hi, dN))

print("== T3 (review a) one-orbital dual f(n) = -b sqrt(n(1-n)), hardness b/(4[n(1-n)]^1.5) (per spin)")
for b in (0.3, 1.0, 2.5):
    for n in (0.5, 0.2, 0.9):
        g = lambda v: 0.5 * (v - np.sqrt(v * v + b * b))
        r = minimize_scalar(lambda v: -(g(v) - v * n), bounds=(-200, 200), method="bounded", options={"xatol": 1e-12})
        f = -r.fun; h = 1e-3
        fn = lambda n: -minimize_scalar(lambda v: -(g(v) - v * n), bounds=(-500, 500), method="bounded", options={"xatol": 1e-13}).fun
        hard = (fn(n + h) - 2 * fn(n) + fn(n - h)) / h ** 2
        print("   b=%.1f n=%.1f  numeric f %.6f  formula %.6f | hardness numeric %.4f formula %.4f" % (b, n, f, -b * np.sqrt(n * (1 - n)), hard, b / 4 / (n * (1 - n)) ** 1.5))
print("   matrix dual: T(P) = -Tr sqrt( R W R ), R = sqrt(P(1-P)); exact iff [D,W]=0, otherwise an upper bound")
for comm in (True, False):
    worst = 0; sign = []
    for _ in range(200):
        d = 3; A = rng.normal(size=(d, 2)); W = A @ A.T + 0.1 * np.eye(d)
        if comm:
            w, Uv = np.linalg.eigh(W); D = (Uv * rng.normal(size=d)) @ Uv.T
        else:
            D = rng.normal(size=(d, d)); D = (D + D.T) / 2
        Om, P = pinch_atom(D, W)
        T = Om - np.trace(D @ P)
        R = sqrtm_psd(P @ (np.eye(d) - P))[0]
        form = -np.trace(sqrtm_psd(R @ W @ R)[0])
        worst = max(worst, abs(T - form)); sign.append(T - form)
    print("   commuting=%s: max |T - formula| = %.2e, min (T - formula) = %.2e, max = %.2e" % (comm, worst, min(sign), max(sign)))

print("== T4 SCC problem: dual Phi(v,mu) = 2 sum Omega_i(eps+v-mu) + mu N - v.n0 - 1/2 v J^-1 v ; primal = dual, uniqueness, charges, forces")
def Phi(tb, J, x, Vext=None):
    v, mu = x[:-1], x[-1]; Vext = tb.zeroV() if Vext is None else Vext
    f = Pinch(tb); Om, N, P = f.omega([Vext[i] + v[i] * np.eye(tb.dims[i]) for i in range(tb.na)], mu, range(tb.na))
    return 2 * Om + mu * tb.nval.sum() - v @ tb.nval - 0.5 * v @ np.linalg.solve(J, v)
tb = water(); J = tb.coulomb()
print("   J eigenvalues (water, Gaussian charges with self-energy):", np.round(np.linalg.eigvalsh(J), 3))
scc = SCC(Pinch(tb), J); E, P, dn = scc.solve()
sols = []
for k in range(6):
    r = minimize(lambda x: -Phi(tb, J, x), np.r_[rng.normal(size=tb.na) * 5, -15 + 5 * rng.normal()], method="BFGS", options={"gtol": 1e-10})
    sols.append(np.r_[-r.fun, r.x])
sols = np.array(sols)
print("   E_tot from SCF residual solve %.8f ; dual maxima from 6 random starts: %s" % (E, np.round(sols[:, 0], 8)))
print("   spread of v* over starts %.1e ; v* - J dn = %.1e ; SCF residual %.1e ; sum dn = %.1e" % (np.ptp(sols[:, 1:-1], axis=0).max(), np.abs(sols[0, 1:-1] - J @ dn).max(), scc.resid, dn.sum()))
h = 1e-4; g = []
for i in range(tb.na):
    Vp = tb.zeroV(); Vp[i] = Vp[i] + h * np.eye(tb.dims[i]); Vm = tb.zeroV(); Vm[i] = Vm[i] - h * np.eye(tb.dims[i])
    g.append((scc.solve(Vp, dn)[0] - scc.solve(Vm, dn)[0]) / (2 * h))
print("   charges: dE_tot/dv_ext,i =", np.round(g, 6), " vs populations used in the Coulomb term", np.round(dn + tb.nval, 6))
def geom(dz):
    t = np.radians(104.5 / 2)
    return molecule(["O", "H", "H"], [[0, 0, 0], [0.96 * np.sin(t), 0, 0.96 * np.cos(t) + dz], [-0.96 * np.sin(t), 0, 0.96 * np.cos(t)]])
d = 1e-4; xs = sols[0, 1:]
tot = (SCC(Pinch(geom(d)), geom(d).coulomb()).solve()[0] - SCC(Pinch(geom(-d)), geom(-d).coulomb()).solve()[0]) / (2 * d)
par = (Phi(geom(d), geom(d).coulomb(), xs) - Phi(geom(-d), geom(-d).coulomb(), xs)) / (2 * d)
print("   force (envelope): total dE/dz_H = %.6f eV/A ; partial at frozen (v*,mu*) = %.6f" % (tot, par))
xs2 = xs + np.r_[0.05 * rng.normal(size=tb.na), 0.0]
par2 = (Phi(geom(d), geom(d).coulomb(), xs2) - Phi(geom(-d), geom(-d).coulomb(), xs2)) / (2 * d)
print("   with v off by ~0.05 eV: energy error %.2e eV (second order), frozen-v force error %.2e eV/A (first order)" % (Phi(tb, J, xs2) - Phi(tb, J, xs), par2 - tot))

print("== T5 over-softness where the energy is exact (perfect pairing): bare alpha_pinch >= alpha_exact")
T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
pos = np.r_[[np.zeros(3)], 1.09 * T]
hop = {(0, j + 1): np.r_[0.5, np.sqrt(3) * 0.5 * T[j]].reshape(4, 1) * 6.0 for j in range(4)}
dipC = np.zeros((3, 4, 4))
for a in range(3): dipC[a, 0, a + 1] = dipC[a, a + 1, 0] = DSP
for label, eC, eH in (("methane-like, all on-site equal", 0.0, 0.0), ("same, eps_H shifted by 2 eV", 0.0, 2.0)):
    m = TB(pos, [np.eye(4) * eC] + [[[eH]]] * 4, hop, [4, 1, 1, 1, 1], [dipC] + [np.zeros((3, 1, 1))] * 4)
    out = []
    for f in (Exact(m), Pinch(m), BondPinch(m, eta=1e-3)):
        a, p, q, E = SCC(f).polarizability()
        out.append((E, a[2, 2]))
    m0 = TB(pos, m.eps, hop, m.nval)
    a0 = [SCC(f).polarizability()[0][2, 2] for f in (Exact(m0), Pinch(m0), BondPinch(m0, eta=1e-3))]
    print("   %-32s charge-flow only (no on-site s-p dipole): alpha_zz exact %.5f pinch %.5f bond %.5f" % (label, *a0))
    print("   %-32s E exact %.5f pinch %.5f bond %.5f | alpha_zz exact %.4f pinch %.4f bond %.4f" % (label, out[0][0], out[1][0], out[2][0], out[0][1], out[1][1], out[2][1]))

print("== review (b): off-site Coulomb without self-energy, two equivalent one-orbital sites, spinless: E(x) = -2b sqrt(1/4-x^2) - k x^2")
for b, k in ((1.0, 1.0), (1.0, 1.9), (1.0, 2.1), (1.0, 4.0), (0.1, 1.0)):
    xs_ = np.linspace(-0.5, 0.5, 200001); Ex = -2 * b * np.sqrt(0.25 - xs_ ** 2) - k * xs_ ** 2
    x0 = abs(xs_[Ex.argmin()])
    Eu = -2 * b * np.sqrt(0.25 - xs_ ** 2) + (2 * k - k) * xs_ ** 2   # with self-energy U=2k on each site: K=[[2k,k],[k,2k]]
    print("   b=%.1f k=%.1f : minimiser |x| = %.4f (%s; threshold k=2b) ; with self-energy U=2k: |x| = %.4f" % (b, k, x0, "symmetric" if x0 < 1e-4 else "DISPROPORTIONATED", abs(xs_[Eu.argmin()])))

print("== review (c): two non-interacting dimers, shared mu: x = -d/sqrt((bA+bB)^2+d^2); exact 0 while |d| < bA+bB")
for bA, bB, dd in ((1.0, 1.0, 0.5), (1.0, 2.0, 1.0), (0.5, 0.7, 1.0), (1.0, 1.0, 2.5)):
    m = TB(np.zeros((4, 3)), [[[dd]], [[dd]], [[0.0]], [[0.0]]], {(0, 1): [[-bA]], (2, 3): [[-bB]]}, [1, 1, 1, 1])
    _, P = Pinch(m).band(m.zeroV()); x = P[0][0, 0] + P[1][0, 0] - 1
    _, Pe = Exact(m).band(m.zeroV()); xe = Pe[0][0, 0] + Pe[1][0, 0] - 1
    _, Pf = Pinch(m, frag=True).band(m.zeroV()); _, Pb = BondPinch(m, eta=1e-6).band(m.zeroV())
    print("   bA=%.1f bB=%.1f d=%.1f : pinch shared mu x = %+.6f, formula %+.6f | exact %+.3f | per-fragment mu %+.1e | bond-resolved %+.1e" % (bA, bB, dd, x, -dd / np.hypot(bA + bB, dd), xe, Pf[0][0, 0] + Pf[1][0, 0] - 1, Pb[0][0, 0] + Pb[1][0, 0] - 1))

print("== review (d): uniqueness of mu")
m = TB(np.zeros((2, 3)), [[[-1.0]], [[1.0]]], {}, [1, 1])
print("   no hopping, levels -1,+1, N=1 per spin: Omega_loc + mu N at mu = -0.9, 0, 0.9:", [round(Pinch(m).omega(m.zeroV(), mu, [0, 1])[0] + mu, 12) for mu in (-0.9, 0.0, 0.9)], "(flat: mu not unique, energy and populations unique)")
for t in (1e-3, 1e-1):
    m = TB(np.zeros((2, 3)), [[[-1.0]], [[1.0]]], {(0, 1): [[t]]}, [1, 1]); h = 1e-4
    g = lambda mu: Pinch(m).omega(m.zeroV(), mu, [0, 1])[0] + mu
    print("   hopping %.0e: d2/dmu2 at mu=0 = %.3e (analytic -sum w/(2 s^3) = %.3e) -> strictly concave, mu unique but ill-conditioned as t->0" % (t, (g(h) - 2 * g(0) + g(-h)) / h ** 2, -t * t / (1 + t * t) ** 1.5))
