"""Toy check of the seam: one density matrix per atom generates bonding (atom-pinched trace
functional), far field (multipoles = Tr(P M_lm)) and penetration (same amplitudes on compact bumps).
No fitted model, no training: parameters below are arbitrary but fixed.  Units: eV, Angstrom, e.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sonine import Bump  # noqa: E402
from tensors import I3, Table, radial_tensors  # noqa: E402

KE = 14.399645  # e^2/Angstrom in eV


def make_bumps(variant=0):
    """Bump list. variant changes ONLY invisible shape information (N, radius) of the electron channels."""
    if variant == 0:
        X = [Bump(3, 0.8), Bump(3, 2.2), Bump(3, 2.5), Bump(4, 2.4), Bump(5, 2.5)]
        H = [Bump(3, 0.5), Bump(3, 1.8)]
    else:
        X = [Bump(3, 0.8), Bump(4, 1.9), Bump(2, 2.3), Bump(5, 2.0), Bump(4, 2.2)]
        H = [Bump(3, 0.5), Bump(5, 2.0)]
    return X + H


ELEM = {
    "X": dict(norb=4, Zv=6.0, bumps=dict(core=0, ss=1, pp=2, sp=3, t=4), dsp=0.45, theta=0.20, D0=np.diag([-16.0, -6.0, -6.0, -6.0])),
    "H": dict(norb=1, Zv=1.0, bumps=dict(core=5, ss=6), D0=np.diag([3.0])),
}


MU = [0.0]


def d0(el):
    return ELEM[el]["D0"] - MU[0] * np.eye(ELEM[el]["norb"])


def sources(el, P, core=True):
    """Linear map: density matrix (per spin) -> list of (bump, tensor). Electrons are negative."""
    e = ELEM[el]
    b = e["bumps"]
    P = 0.5 * (P + P.T)
    out = [(b["core"], e["Zv"])] if core else []
    out.append((b["ss"], -2 * P[0, 0]))
    if e["norb"] == 4:
        pp = P[1:, 1:]
        out.append((b["pp"], -2 * np.trace(pp)))
        out.append((b["sp"], 4 * e["dsp"] * P[0, 1:]))  # density -mu.grad g, mu = -4 d P_sp
        out.append((b["t"], -2 * e["theta"] * (pp - np.trace(pp) / 3 * I3)))  # (1/2) Theta : grad grad g
    return out


def multipoles(el, P):
    e = ELEM[el]
    P = 0.5 * (P + P.T)
    q = e["Zv"] - 2 * np.trace(P)
    mu = -4 * e["dsp"] * P[0, 1:] if e["norb"] == 4 else np.zeros(3)
    th = -4 * e["theta"] * (P[1:, 1:] - np.trace(P[1:, 1:]) / 3 * I3) if e["norb"] == 4 else np.zeros((3, 3))
    return q, mu, th


def contract(Dt, src_i, src_j):
    e = 0.0
    for ba, Ta in src_i:
        for bb, Tb in src_j:
            na, nb = np.ndim(Ta), np.ndim(Tb)
            e += (-1) ** nb * np.sum(np.multiply.outer(Ta, Tb) * Dt[ba, bb][na + nb])
    return e


def hop(el_i, el_j, Rij):
    """Slater-Koster block <orb_i|h|orb_j>, strictly finite range (2.6 A), arbitrary fixed radial functions."""
    r = np.linalg.norm(Rij)
    if r >= 2.6:
        return np.zeros((ELEM[el_i]["norb"], ELEM[el_j]["norb"]))
    n = Rij / r
    f = np.exp(-(r - 1.0) / 0.45) * (1 - (r / 2.6) ** 2) ** 3
    Vss, Vsp, Vpps, Vppp = -5.0 * f, 6.0 * f, 6.5 * f, -2.0 * f
    ni, nj = ELEM[el_i]["norb"], ELEM[el_j]["norb"]
    h = np.zeros((ni, nj))
    h[0, 0] = Vss
    if nj == 4:
        h[0, 1:] = n * Vsp
    if ni == 4:
        h[1:, 0] = -n * Vsp
    if ni == 4 and nj == 4:
        h[1:, 1:] = np.multiply.outer(n, n) * Vpps + (I3 - np.multiply.outer(n, n)) * Vppp
    return h


def pinch(D, G):
    """E = Tr D - Tr sqrt(D^2 + G) (both spins);  P = dE/d(2D) = (1 - sym(M^-1/2 D))/2."""
    w, U = np.linalg.eigh(D @ D + G)
    w = np.maximum(w, 1e-300)
    rootinv = (U / np.sqrt(w)) @ U.T
    X = rootinv @ D
    return np.trace(D) - np.sqrt(w).sum(), 0.5 * (np.eye(len(D)) - 0.5 * (X + X.T))


class System:
    def __init__(self, els, pos, table, field=np.zeros(3), phi0=0.0, self_term=True):
        self.els, self.pos, self.tab, self.field, self.phi0, self.self_term = els, np.asarray(pos, float), table, field, phi0, self_term
        n = len(els)
        self.G = []
        for i in range(n):
            G = np.zeros((ELEM[els[i]]["norb"],) * 2)
            for j in range(n):
                if j != i:
                    h = hop(els[i], els[j], self.pos[j] - self.pos[i])
                    G += h @ h.T
            self.G.append(G)
        used = lambda el: list(ELEM[el]["bumps"].values())
        self.Dt = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    self.Dt[i, i] = {(a, b): self._self(a, b) for a in used(els[i]) for b in used(els[i])}
                else:
                    R = self.pos[j] - self.pos[i]
                    self.Dt[i, j] = {(a, b): radial_tensors(table.p[a, b].fk(float(np.linalg.norm(R))), R) for a in used(els[i]) for b in used(els[j])}

    def _self(self, a, b):
        f = self.tab.p[a, b].fk0()
        dd = np.multiply.outer(I3, I3)
        return [np.asarray(f[0]), np.zeros(3), I3 * f[1], np.zeros((3, 3, 3)), (dd + dd.transpose(0, 2, 1, 3) + dd.transpose(0, 3, 1, 2)) * f[2]]

    def ext(self, i, P):
        q, mu, _ = multipoles(self.els[i], P)
        return q * (self.phi0 - self.field @ self.pos[i]) - mu @ self.field

    def e_es(self, Ps, pairs=None):
        n = len(self.els)
        src = [sources(self.els[i], Ps[i]) for i in range(n)]
        e = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if pairs is None or (i, j) in pairs:
                    e += KE * contract(self.Dt[i, j], src[i], src[j])
            if pairs is None:
                if self.self_term:  # on-site Coulomb of the atom's own density (core-core constant dropped)
                    core = [src[i][0]]
                    e += 0.5 * KE * (contract(self.Dt[i, i], src[i], src[i]) - contract(self.Dt[i, i], core, core))
                e += self.ext(i, Ps[i])
        return e

    def V(self, Ps):
        """dE_es/dP_i[a,b] by linearity of the source map (exact; E_es is quadratic in P)."""
        n = len(self.els)
        src = [sources(self.els[i], Ps[i]) for i in range(n)]
        out = []
        for i in range(n):
            no = ELEM[self.els[i]]["norb"]
            Vi = np.zeros((no, no))
            for a in range(no):
                for b in range(a, no):
                    E = np.zeros((no, no))
                    E[a, b] = 1.0
                    bs = sources(self.els[i], E, core=False)
                    v = sum(KE * contract(self.Dt[i, j], bs, src[j]) for j in range(n) if j != i)
                    if self.self_term:
                        v += KE * contract(self.Dt[i, i], bs, src[i])
                    v += self.ext(i, E) - self.ext(i, np.zeros((no, no)))
                    Vi[a, b] = Vi[b, a] = v
            out.append(Vi)
        return out

    def total(self, Ps, Ds):
        e = self.e_es(Ps)
        for i, el in enumerate(self.els):
            Ei, _ = pinch(Ds[i], self.G[i])
            e += Ei - 2 * np.sum(Ps[i] * (Ds[i] - d0(el)))
        return e

    def scf(self, P0=None, tol=1e-12, **_):
        """Stationary point of E_tot: D_i = D0_i + V_i[P(D)]/2, solved as a root problem in the
        independent entries of the symmetric D_i (Powell hybrid; the minimisation over P is convex)."""
        from scipy import optimize

        idx = [np.triu_indices(ELEM[el]["norb"]) for el in self.els]
        sizes = [len(i[0]) for i in idx]

        def unpack(x):
            out, o = [], 0
            for el, ind, n in zip(self.els, idx, sizes):
                D = np.zeros((ELEM[el]["norb"],) * 2)
                D[ind] = x[o : o + n]
                out.append(D + np.triu(D, 1).T)
                o += n
            return out

        def pack(Ds):
            return np.concatenate([D[ind] for D, ind in zip(Ds, idx)])

        def resid(x):
            Ds = unpack(x)
            Ps = [pinch(D, G)[1] for D, G in zip(Ds, self.G)]
            return pack([d0(el) + 0.5 * v for el, v in zip(self.els, self.V(Ps))]) - x

        Ds = [d0(el) for el in self.els] if P0 is None else [d0(el) + 0.5 * v for el, v in zip(self.els, self.V(P0))]
        sol = optimize.root(resid, pack(Ds), method="hybr", tol=tol)
        self.converged = bool(np.abs(resid(sol.x)).max() < 1e-8)
        Ds = unpack(sol.x)
        Ps = [pinch(D, G)[1] for D, G in zip(Ds, self.G)]
        return self.total(Ps, Ds), Ps, Ds, sol.nfev


def point_inter(sysm, Ps, A, B):
    """Point-multipole energy between atom sets A and B from q, mu, Theta = Tr(P M_lm)."""
    e = 0.0
    for i in A:
        for j in B:
            R = sysm.pos[j] - sysm.pos[i]
            r = np.linalg.norm(R)
            D = radial_tensors([(-1) ** k * float(np.prod(np.arange(1, 2 * k, 2))) / r ** (2 * k + 1) for k in range(5)], R)
            mi = multipoles(sysm.els[i], Ps[i])
            mj = multipoles(sysm.els[j], Ps[j])
            si = [mi[0], -mi[1], 0.5 * mi[2]]
            sj = [mj[0], -mj[1], 0.5 * mj[2]]
            for Ta in si:
                for Tb in sj:
                    e += KE * (-1) ** np.ndim(Tb) * np.sum(np.multiply.outer(Ta, Tb) * D[np.ndim(Ta) + np.ndim(Tb)])
    return e


def water(shift=np.zeros(3), rot=0.0):
    th = np.deg2rad(104.5) / 2
    p = np.array([[0, 0, 0], [0.96 * np.sin(th), 0, 0.96 * np.cos(th)], [-0.96 * np.sin(th), 0, 0.96 * np.cos(th)]])
    c, s = np.cos(rot), np.sin(rot)
    Rm = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return ["X", "H", "H"], p @ Rm.T + shift


def main():
    rng = np.random.default_rng(1)
    print("== S1 representability of the pinched density matrix: P = dE/d(2D), 0 <= P <= 1")
    worst_lo, worst_hi, worst_fd = 1.0, 0.0, 0.0
    for _ in range(2000):
        D = rng.normal(size=(4, 4)) * rng.choice([0.1, 1, 5])
        D = D + D.T
        h = rng.normal(size=(4, rng.integers(1, 9))) * rng.choice([0.01, 1, 5])
        G = h @ h.T
        E, P = pinch(D, G)
        w = np.linalg.eigvalsh(P)
        worst_lo, worst_hi = min(worst_lo, w[0]), max(worst_hi, w[-1])
        dD = rng.normal(size=(4, 4)) * 1e-5
        dD = dD + dD.T
        fd = (pinch(D + dD, G)[0] - pinch(D - dD, G)[0]) / 2
        worst_fd = max(worst_fd, abs(fd - 2 * np.sum(P * dD)) / (abs(fd) + 1e-12))
    print(f"  2000 random (D, h): min eig(P) {worst_lo:+.3e}, max eig(P) {worst_hi:.6f}, max rel. error of dE = 2 Tr(P dD): {worst_fd:.1e}")

    tab = Table(make_bumps(0))
    els, pos = water()
    sysm = System(els, pos, tab)

    def charge(mu):
        MU[0] = mu
        return sum(multipoles(el, P)[0] for el, P in zip(els, sysm.scf(tol=1e-11)[1]))

    lo, hi = -30.0, -14.0  # total charge is monotone decreasing in mu: one-dimensional root
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if charge(mid) > 0 else (lo, mid)
    MU[0] = 0.5 * (lo + hi)
    print(f"  chemical potential fixed by monomer neutrality (bisection on a monotone function): mu = {MU[0]:.6f} eV")
    t0 = time.time()
    E, Ps, Ds, it = sysm.scf()
    print(f"== S2 self-consistent monomer ('water-like' X H2): E = {E:.10f} eV after {it} residual evaluations ({time.time() - t0:.1f} s)")
    for el, P in zip(els, Ps):
        q, mu, th = multipoles(el, P)
        print(f"  {el}: q {q:+.4f}  |mu| {np.linalg.norm(mu):.4f} eA  |Theta| {np.linalg.norm(th):.4f}  n_s {2 * P[0, 0]:.4f}" + (f"  n_p {2 * np.trace(P[1:, 1:]):.4f}" if el == "X" else ""))
    print(f"  total charge {sum(multipoles(el, P)[0] for el, P in zip(els, Ps)):+.5f}  (mu solved for the neutral monomer, then frozen)")
    Es = []
    for k in range(4):
        P0 = []
        for el in els:
            n = ELEM[el]["norb"]
            A = rng.normal(size=(n, n))
            w, U = np.linalg.eigh(A + A.T)
            P0.append((U * rng.uniform(0, 1, n)) @ U.T)
        Es.append(sysm.scf(P0=P0)[0])
    print(f"  uniqueness: 4 random starting density matrices -> max |E - E_ref| = {max(abs(e - E) for e in Es):.2e} eV")

    # Coulomb Gram matrix on the space of density-matrix coefficients
    def gram(s):
        basis = []
        for i, el in enumerate(s.els):
            n = ELEM[el]["norb"]
            for a in range(n):
                for b in range(a, n):
                    Em = np.zeros((n, n))
                    Em[a, b] = Em[b, a] = 1.0
                    basis.append((i, sources(el, Em, core=False)))
        K = np.zeros((len(basis),) * 2)
        for x, (i, sa) in enumerate(basis):
            for y, (j, sb) in enumerate(basis):
                if i == j and not s.self_term:
                    continue
                K[x, y] = KE * contract(s.Dt[i, j], sa, sb)
        return 0.5 * (K + K.T)

    w = np.linalg.eigvalsh(gram(sysm))
    w2 = np.linalg.eigvalsh(gram(System(els, pos, tab, self_term=False)))
    print(f"  Coulomb quadratic form over all {len(w)} density-matrix coefficients: min eigenvalue {w[0]:+.3e} (with on-site term, PSD);  without on-site term {w2[0]:+.3f} (indefinite)")

    print("== S3 Hellmann-Feynman: multipoles defined by populations ARE the energy derivatives")
    h = 1e-4
    mu_tot = sum(multipoles(el, P)[0] * p + multipoles(el, P)[1] for el, P, p in zip(els, Ps, pos))
    for ax in (0, 2):
        f = np.zeros(3)
        f[ax] = h
        dE = (System(els, pos, tab, field=f).scf()[0] - System(els, pos, tab, field=-f).scf()[0]) / (2 * h)
        print(f"  -dE_scf/dF_{'xyz'[ax]} = {-dE:+.8f}   dipole from populations = {mu_tot[ax]:+.8f}")
    dE = (System(els, pos, tab, phi0=h).scf()[0] - System(els, pos, tab, phi0=-h).scf()[0]) / (2 * h)
    print(f"  dE_scf/dphi0 = {dE:+.8f}   total charge from populations = {sum(multipoles(el, P)[0] for el, P in zip(els, Ps)):+.8f}")

    print("== S4 forces need no response term: d E_scf/dx = dE/dx at frozen (P, D)")
    d = np.zeros_like(pos)
    d[1, 0] = 1e-4
    full = (System(els, pos + d, tab).scf()[0] - System(els, pos - d, tab).scf()[0]) / 2e-4
    froz = (System(els, pos + d, tab).total(Ps, Ds) - System(els, pos - d, tab).total(Ps, Ds)) / 2e-4
    print(f"  SCF finite difference {full:+.8f} eV/A   frozen-variable partial derivative {froz:+.8f} eV/A")

    print("== S5 far-field invariance for a dimer (all intermolecular distances > a_i + a_j = 5.0 A)")
    els2, pos2 = water(shift=np.array([0.3, 0.8, 7.4]), rot=0.9)
    de, dp = els + els2, np.vstack([pos, pos2])
    A, B = [0, 1, 2], [3, 4, 5]
    inter = {(i, j) for i in A for j in B}
    dm = min(np.linalg.norm(dp[i] - dp[j]) for i in A for j in B)
    res = {}
    for variant in (0, 1):
        tb = Table(make_bumps(variant))
        dim = System(de, dp, tb)
        Ed, Pd, Dd, _ = dim.scf()
        Em = System(els, pos, tb).scf()[0] + System(els2, pos2, tb).scf()[0]
        res[variant] = (dim, Pd, Ed, Em)
        print(f"  shape set {variant}: min distance {dm:.2f} A; inter-fragment Coulomb at SCF {dim.e_es(Pd, inter):+.12f} eV, point multipoles of the same P {point_inter(dim, Pd, A, B):+.12f} eV;  E_int = {Ed - Em:+.9f} eV")
    dim0, P0d = res[0][0], res[0][1]
    dim1 = res[1][0]
    print(f"  fixed P, invisible shapes changed 0 -> 1: inter-fragment energy {dim0.e_es(P0d, inter):+.12f} -> {dim1.e_es(P0d, inter):+.12f} eV;  intra-fragment Coulomb changes by {(dim1.e_es(P0d) - dim1.e_es(P0d, inter)) - (dim0.e_es(P0d) - dim0.e_es(P0d, inter)):+.4f} eV")
    q0 = [multipoles(e, p)[0] for e, p in zip(de, res[0][1])]
    q1 = [multipoles(e, p)[0] for e, p in zip(de, res[1][1])]
    print(f"  honest caveat: after re-converging, shapes change P through the intramolecular near field: max |dq| = {max(abs(a - b) for a, b in zip(q0, q1)):.4f} e")

    print("== S6 separation limit (fixed mu)")
    for dist in (7.4, 20.0, 200.0):
        e2, p2 = water(shift=np.array([0.3, 0.8, dist]), rot=0.9)
        dim = System(els + e2, np.vstack([pos, p2]), tab)
        Ed, Pd, _, _ = dim.scf()
        Em = E + System(e2, p2, tab).scf()[0]
        qa = sum(multipoles(e, p)[0] for e, p in zip(els, Pd[:3]))
        print(f"  d = {dist:6.1f} A: E_dimer - E_A - E_B = {Ed - Em:+.3e} eV   fragment charge {qa:+.6f} (monomer {sum(multipoles(e, p)[0] for e, p in zip(els, Ps)):+.6f})")

    print("== S7 penetration sees hybridisation: same charge, different s/p split, potential of the X atom at distance r")
    b = make_bumps(0)
    for r in (1.2, 1.7, 2.2, 2.6):
        v = [KE * (6.0 * b[0].pot(r) - ns * b[1].pot(r) - (6.3 - ns) * b[2].pot(r)) for ns in (1.9, 1.5)]
        print(f"  r = {r}: n_s=1.9 -> {float(v[0]):+.5f} eV/e   n_s=1.5 -> {float(v[1]):+.5f} eV/e   point charge -0.3: {-0.3 * KE / r:+.5f}")

    print("== S8 cost of one pair (numpy, not optimised): radial functions + tensors + contraction")
    dim = res[0][0]
    R = dp[3] - dp[0]
    t0 = time.time()
    for _ in range(200):
        Dt = {(a_, b_): radial_tensors(tab.p[a_, b_].fk(2.9), R * 2.9 / np.linalg.norm(R)) for a_ in range(5) for b_ in range(5)}
    t1 = time.time()
    s1, s2 = sources("X", P0d[0]), sources("X", P0d[3])
    for _ in range(200):
        contract(Dt, s1, s2)
    t2 = time.time()
    print(f"  X-X pair, 5x5 shape pairs, l<=2: tensors {1e3 * (t1 - t0) / 200:.2f} ms, contraction {1e3 * (t2 - t1) / 200:.2f} ms (python overhead dominated)")


if __name__ == "__main__":
    main()
