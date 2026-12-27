"""Toy tight-binding models and three band functionals (linear algebra only, no training).

exact  : full diagonalisation, closed shell, 2 electrons per level
pinch  : atom-pinched trace functional with one shared (or per-fragment) chemical potential
bond   : bond-resolved pinch (this work): one multiplier per bond instead of a shared mu

All three expose  band(V) -> (E_band, [P_i])  with V a list of symmetric on-site potential
matrices (electron potential energy), P_i the per-spin on-site density-matrix block dE/dV_i / 2.
Energies in eV, lengths in Angstrom.  Electron populations n_i = 2 Tr P_i.
"""
import numpy as np
from scipy.optimize import brentq, minimize, root
from scipy.special import erf

KE = 14.399645  # e^2/(4 pi eps0) in eV*Angstrom


def sqrtm_psd(M):
    w, U = np.linalg.eigh(M)
    w = np.clip(w, 1e-300, None)
    s = np.sqrt(w)
    return (U * s) @ U.T, (U / s) @ U.T


class TB:
    """Orthogonal tight-binding model: atoms with small orbital blocks and pair hopping blocks."""

    def __init__(self, pos, eps, hop, nval, dip=None, U=None):
        self.pos = np.asarray(pos, float)
        self.eps = [np.atleast_2d(np.asarray(e, float)) for e in eps]
        self.na = len(self.eps)
        self.dims = [len(e) for e in self.eps]
        self.off = np.r_[0, np.cumsum(self.dims)]
        self.hop = {}
        for (i, j), h in hop.items():
            h = np.asarray(h, float).reshape(self.dims[i], self.dims[j])
            self.hop[(i, j)] = h
            self.hop[(j, i)] = h.T
        self.bonds = sorted({(min(i, j), max(i, j)) for (i, j) in self.hop})
        self.nbr = [[j for (a, j) in self.hop if a == i] for i in range(self.na)]
        self.nval = np.asarray(nval, float)          # valence electrons per atom (both spins)
        self.dip = dip if dip is not None else [np.zeros((3, d, d)) for d in self.dims]
        self.U = np.asarray(U, float) if U is not None else np.full(self.na, 10.0)

    def sl(self, i):
        return slice(self.off[i], self.off[i + 1])

    def H(self, V=None):
        n = self.off[-1]
        H = np.zeros((n, n))
        for i in range(self.na):
            H[self.sl(i), self.sl(i)] = self.eps[i] + (0 if V is None else V[i])
        for (i, j), h in self.hop.items():
            H[self.sl(i), self.sl(j)] = h
        return H

    def W(self, i):
        W = np.zeros((self.dims[i],) * 2)
        for j in self.nbr[i]:
            W += self.hop[(i, j)] @ self.hop[(i, j)].T
        return W

    def fragments(self):
        lab = list(range(self.na))
        def f(a):
            while lab[a] != a:
                a = lab[a]
            return a
        for i, j in self.bonds:
            lab[f(i)] = f(j)
        roots = sorted({f(a) for a in range(self.na)})
        return [[a for a in range(self.na) if f(a) == r] for r in roots]

    def coulomb(self):
        """Gaussian-charge Coulomb matrix, J_ii = U_i.  Positive definite by construction."""
        sig = KE / (np.sqrt(np.pi) * self.U)
        r = np.linalg.norm(self.pos[:, None] - self.pos[None], axis=-1)
        J = np.empty((self.na, self.na))
        for i in range(self.na):
            for j in range(self.na):
                if i == j:
                    J[i, j] = self.U[i]
                else:
                    J[i, j] = KE * erf(r[i, j] / np.sqrt(2 * (sig[i] ** 2 + sig[j] ** 2))) / r[i, j]
        return J

    def zeroV(self):
        return [np.zeros((d, d)) for d in self.dims]

    def fieldV(self, F):
        """Potential-energy matrices of an electron (charge -1) in a uniform field F (V/Angstrom)."""
        F = np.asarray(F, float)
        return [(F @ self.pos[i]) * np.eye(self.dims[i]) + np.einsum("a,aij->ij", F, self.dip[i]) for i in range(self.na)]

    def dipole(self, P):
        """Electronic + core dipole (e*Angstrom); P per-spin blocks."""
        p = np.zeros(3)
        for i in range(self.na):
            p += (self.nval[i] - 2 * np.trace(P[i])) * self.pos[i] - 2 * np.einsum("aij,ji->a", self.dip[i], P[i])
        return p


# ----------------------------------------------------------------------------- band functionals
class Exact:
    name = "exact"

    def __init__(self, tb, nocc=None, frag=False):
        self.tb = tb
        self.nocc = int(round(tb.nval.sum() / 2)) if nocc is None else nocc
        self.frag = tb.fragments() if frag else None

    def band(self, V):
        tb = self.tb
        H = tb.H(V)
        if self.frag is None:
            w, C = np.linalg.eigh(H)
            Co = C[:, : self.nocc]
            self.gap = w[self.nocc] - w[self.nocc - 1] if self.nocc < len(w) else np.inf
            P = Co @ Co.T
            return 2 * w[: self.nocc].sum(), [P[tb.sl(i), tb.sl(i)] for i in range(tb.na)]
        E, Pl, self.gap = 0.0, [None] * tb.na, np.inf
        for fr in self.frag:
            idx = np.concatenate([np.arange(tb.off[i], tb.off[i + 1]) for i in fr])
            w, C = np.linalg.eigh(H[np.ix_(idx, idx)])
            no = int(round(tb.nval[fr].sum() / 2))
            E += 2 * w[:no].sum()
            P = C[:, :no] @ C[:, :no].T
            o = 0
            for i in fr:
                Pl[i] = P[o:o + tb.dims[i], o:o + tb.dims[i]]
                o += tb.dims[i]
        return E, Pl


def pinch_atom(D, W):
    """Omega_i = 1/2 Tr D - 1/2 Tr sqrt(D^2 + W) and P_i = dOmega_i/dD (per spin)."""
    S, Si = sqrtm_psd(D @ D + W)
    return 0.5 * np.trace(D) - 0.5 * np.trace(S), 0.5 * np.eye(len(D)) - 0.25 * (Si @ D + D @ Si)


class Pinch:
    """Atom-pinched functional; mu shared by all atoms (frag=False) or one mu per connected fragment."""
    name = "pinch"

    def __init__(self, tb, frag=False, nel=None):
        self.tb = tb
        self.Wl = [tb.W(i) for i in range(tb.na)]
        self.groups = tb.fragments() if frag else [list(range(tb.na))]
        self.nel = nel  # optional per-group electron numbers (both spins)

    def omega(self, V, mu, atoms):
        tb = self.tb
        Om, N, P = 0.0, 0.0, {}
        for i in atoms:
            o, p = pinch_atom(tb.eps[i] + V[i] - mu * np.eye(tb.dims[i]), self.Wl[i])
            Om += o
            N += np.trace(p)
            P[i] = p
        return Om, N, P

    def band(self, V):
        tb = self.tb
        E, Pl, self.mu = 0.0, [None] * tb.na, []
        for g, atoms in enumerate(self.groups):
            Ns = (tb.nval[atoms].sum() if self.nel is None else self.nel[g]) / 2
            lo = min(np.linalg.eigvalsh(tb.eps[i] + V[i]).min() for i in atoms) - 1
            hi = max(np.linalg.eigvalsh(tb.eps[i] + V[i]).max() for i in atoms) + 1
            f = lambda m: self.omega(V, m, atoms)[1] - Ns
            while f(lo) > 0:
                lo -= 2 * (hi - lo)
            while f(hi) < 0:
                hi += 2 * (hi - lo)
            mu = brentq(f, lo, hi, xtol=1e-14, rtol=1e-15)
            Om, N, P = self.omega(V, mu, atoms)
            E += 2 * (Om + mu * Ns)
            for i in atoms:
                Pl[i] = P[i]
            self.mu.append(mu)
        return E, Pl


class BondPinch:
    """Bond-resolved pinch.  Atom i has channels c = bonds (i,j); channel weights Pi_ic are PSD and sum
    to the identity.  D_ic = eps_i + V_i - lam_c;  M_i = W_i + sum_c D_ic Pi_ic D_ic;
    Omega_i = 1/2 sum_c Tr(Pi_ic D_ic) - 1/2 Tr sqrt(M_i);  E = 2 max_lam [sum_i Omega_i + sum_b lam_b nu_b].
    With all lam equal this is exactly the shared-mu pinch."""
    name = "bond"

    def __init__(self, tb, eta=1.0, lone="share", kappa=0.0):
        """lone="share": the non-bonding (lone-pair) weight of an atom is shared among its bond channels.
        lone="own": it forms a separate channel with its own per-atom multiplier and fixed electron count."""
        self.tb = tb
        self.kappa = kappa * np.ones(tb.na)   # through-atom tie between bond multipliers (1/eV); inf -> shared mu
        self.Wl = [tb.W(i) for i in range(tb.na)]
        nb = len(tb.bonds)
        self.bid = {}
        for k, (i, j) in enumerate(tb.bonds):
            self.bid[(i, j)] = self.bid[(j, i)] = k
        self.Pi = {}
        self.chan = [[] for _ in range(tb.na)]      # per atom: list of (multiplier index, weight matrix)
        self.nu = np.zeros(nb + (tb.na if lone == "own" else 0))
        for i in range(tb.na):
            d = tb.dims[i]
            w, Uv = np.linalg.eigh(self.Wl[i] + eta ** 2 * np.eye(d))
            Wih = (Uv / np.sqrt(w)) @ Uv.T
            Plp = eta ** 2 * (Uv / w) @ Uv.T
            raw = {j: Wih @ tb.hop[(i, j)] @ tb.hop[(i, j)].T @ Wih for j in tb.nbr[i]}
            tot = sum(np.trace(p) for p in raw.values())
            for j, p in raw.items():
                if lone == "share":
                    p = p + np.trace(p) / tot * Plp
                    self.nu[self.bid[(i, j)]] += 0.5 * tb.nval[i] * np.trace(p) / d
                else:
                    self.nu[self.bid[(i, j)]] += 0.5 * np.trace(p)
                self.chan[i].append((self.bid[(i, j)], p))
            if lone == "own":
                self.chan[i].append((nb + i, Plp))
                self.nu[nb + i] = 0.5 * tb.nval[i] - 0.5 * tot
        self.lam = None

    def G(self, lam, V, want_P=False):
        tb = self.tb
        val = lam @ self.nu
        grad = self.nu.copy()
        Pl = []
        for i in range(tb.na):
            d = tb.dims[i]
            M = self.Wl[i].copy()
            lin = 0.0
            Xs = []
            for c, Pi in self.chan[i]:
                D = tb.eps[i] + V[i] - lam[c] * np.eye(d)
                M += D @ Pi @ D
                lin += np.trace(Pi @ D)
                Xs.append((c, Pi, Pi @ D))
            S, Si = sqrtm_psd(M)
            val += 0.5 * lin - 0.5 * np.trace(S)
            P = 0.5 * np.eye(d)
            for c, Pi, X in Xs:
                grad[c] -= 0.5 * np.trace(Pi) - 0.25 * np.trace(Si @ (X + X.T))
                P -= 0.25 * (X @ Si + Si @ X.T)
            Pl.append(P)
            if self.kappa[i] > 0:   # concave tie -kappa/2 sum_{c<c'} (lam_c - lam_c')^2 over the channels of atom i
                cs = [c for c, _ in self.chan[i]]
                for a in range(len(cs)):
                    for b in range(a + 1, len(cs)):
                        dl = lam[cs[a]] - lam[cs[b]]
                        val -= 0.5 * self.kappa[i] * dl * dl
                        grad[cs[a]] -= self.kappa[i] * dl
                        grad[cs[b]] += self.kappa[i] * dl
        return (val, grad, Pl) if want_P else (val, grad)

    def band(self, V):
        if self.lam is None:
            self.lam = np.full(len(self.nu), np.mean([np.trace(e) / len(e) for e in self.tb.eps]))
        r = minimize(lambda l: tuple(-x for x in self.G(l, V)), self.lam, jac=True, method="BFGS", options={"gtol": 1e-11, "maxiter": 2000})
        lam = r.x
        s = root(lambda l: self.G(l, V)[1], lam, method="hybr", tol=1e-13)
        if np.abs(s.fun).max() < np.abs(r.jac).max():
            lam = s.x
        self.lam = lam
        val, grad, Pl = self.G(lam, V, True)
        self.res = np.abs(grad).max()
        return 2 * val, Pl


# ----------------------------------------------------------------------------- SCC layer
class SCC:
    """E = E_band[V] - sum_i vH_i n_i + 1/2 dn J dn,  V_i = V_ext,i + vH_i 1,  vH = J dn, dn = n - nval."""

    def __init__(self, fun, J=None):
        self.fun, self.tb = fun, fun.tb
        self.J = J

    def pops(self, P):
        return np.array([2 * np.trace(p) for p in P])

    def solve(self, Vext=None, guess=None):
        tb = self.tb
        Vext = tb.zeroV() if Vext is None else Vext
        if self.J is None:
            E, P = self.fun.band(Vext)
            return E, P, self.pops(P) - tb.nval
        def out(dn):
            V = [Vext[i] + (self.J @ dn)[i] * np.eye(tb.dims[i]) for i in range(tb.na)]
            E, P = self.fun.band(V)
            return E, P
        res = lambda dn: self.pops(out(dn)[1]) - tb.nval - dn
        # solve in the populations n = dn + nval (order one), so that the relative finite-difference
        # step of MINPACK is well defined even when dn = 0
        g0 = np.zeros(tb.na) if guess is None else guess
        s = root(lambda n: res(n - tb.nval), g0 + tb.nval, method="hybr", tol=1e-13)
        dn = s.x - tb.nval
        self.resid = np.abs(res(dn)).max()
        E, P = out(dn)
        dn_out = self.pops(P) - tb.nval
        return E - (self.J @ dn) @ (dn_out + tb.nval) + 0.5 * dn @ self.J @ dn, P, dn_out

    def polarizability(self, h=2e-3):
        """alpha = d(dipole)/dF by central differences (e*A^2/V); also returns zero-field dipole and charges."""
        tb = self.tb
        E0, P0, dn0 = self.solve()
        a = np.zeros((3, 3))
        for k in range(3):
            F = np.zeros(3); F[k] = h
            _, Pp, dp = self.solve(tb.fieldV(F), dn0)
            _, Pm, dm = self.solve(tb.fieldV(-F), dn0)
            a[:, k] = (tb.dipole(Pp) - tb.dipole(Pm)) / (2 * h)
        return a, tb.dipole(P0), -dn0, E0


# ----------------------------------------------------------------------------- toy molecules
HB = 7.62  # hbar^2/m in eV*A^2 (Harrison)
ETA = dict(ss=-1.40, sp=1.84, pps=3.24, ppp=-0.81)
ONS = dict(H=[-13.6], C=[-19.4, -11.1, -11.1, -11.1], O=[-29.1, -14.1, -14.1, -14.1], F=[-36.0, -17.4, -17.4, -17.4])
NVAL = dict(H=1, C=4, O=6, F=7)
HUB = dict(H=12.8, C=10.0, O=13.6, F=17.0)
DSP = 0.45  # <s|x|p_x> in Angstrom for heavy atoms


def sk_block(si, sj, rij):
    """Slater-Koster block between atom i (rows) and atom j (cols); rij = r_j - r_i."""
    d = np.linalg.norm(rij); e = rij / d; f = HB / d ** 2
    B = np.zeros((4, 4))
    B[0, 0] = ETA["ss"] * f
    B[0, 1:] = ETA["sp"] * f * e
    B[1:, 0] = -ETA["sp"] * f * e
    B[1:, 1:] = f * (ETA["ppp"] * np.eye(3) + (ETA["pps"] - ETA["ppp"]) * np.outer(e, e))
    ri = [0] if si == "H" else [0, 1, 2, 3]
    cj = [0] if sj == "H" else [0, 1, 2, 3]
    return B[np.ix_(ri, cj)]


def molecule(symbols, pos, cut_xx=1.75, cut_xh=1.25):
    pos = np.asarray(pos, float)
    hop = {}
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            hh = symbols[i] == "H" and symbols[j] == "H"
            anyh = symbols[i] == "H" or symbols[j] == "H"
            d = np.linalg.norm(pos[j] - pos[i])
            if (hh and d < 0.9) or (anyh and not hh and d < cut_xh) or (not anyh and d < cut_xx):
                hop[(i, j)] = sk_block(symbols[i], symbols[j], pos[j] - pos[i])
    dip = []
    for s in symbols:
        if s == "H":
            dip.append(np.zeros((3, 1, 1)))
        else:
            d = np.zeros((3, 4, 4))
            for a in range(3):
                d[a, 0, a + 1] = d[a, a + 1, 0] = DSP
            dip.append(d)
    return TB(pos, [np.diag(ONS[s]) for s in symbols], hop, [NVAL[s] for s in symbols], dip, [HUB[s] for s in symbols])


def hf():
    return molecule(["F", "H"], [[0, 0, 0], [0, 0, 0.92]])


def water():
    t = np.radians(104.5 / 2)
    return molecule(["O", "H", "H"], [[0, 0, 0], [0.96 * np.sin(t), 0, 0.96 * np.cos(t)], [-0.96 * np.sin(t), 0, 0.96 * np.cos(t)]])


def ethylene():
    t = np.radians(121.5); c = 1.33 / 2
    H = [[s1 * 1.09 * np.sin(t), 0, s2 * (c - 1.09 * np.cos(t))] for s2 in (1, -1) for s1 in (1, -1)]
    return molecule(["C", "C"] + ["H"] * 4, [[0, 0, c], [0, 0, -c]] + H)


def alkane(n):
    """All-trans C_n H_2n+2, carbon zigzag in the xz plane, chain along z."""
    t = np.radians(112.0 / 2); cc = 1.53; ch = 1.09
    C = np.array([[cc * np.cos(t) * (k % 2), 0, cc * np.sin(t) * k] for k in range(n)])
    sym, pos = ["C"] * n, list(C)
    y = np.array([0, 1.0, 0])
    for k in range(n):
        nb = [C[m] - C[k] for m in (k - 1, k + 1) if 0 <= m < n]
        nb = [v / np.linalg.norm(v) for v in nb]
        if len(nb) == 2:
            b = -(nb[0] + nb[1]); b /= np.linalg.norm(b); a = np.radians(109.5 / 2)
            hs = [np.cos(a) * b + s * np.sin(a) * y for s in (1, -1)]
        elif len(nb) == 1:
            u = nb[0]; e1 = np.cross(y, u); e1 /= np.linalg.norm(e1)
            if n > 1 and e1[0] * (1 if k == 0 else -1) * (1 if (k % 2 == 0) else -1) > 0:
                pass
            hs = [-u / 3 + np.sqrt(8) / 3 * (np.cos(p) * e1 + np.sin(p) * y) for p in np.radians([0, 120, 240])]
        else:
            T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
            hs = list(T)
        for hdir in hs:
            sym.append("H"); pos.append(C[k] + ch * hdir)
    return molecule(sym, pos)


def chain(n, t1=-3.0, t2=-2.4, d1=1.35, d2=1.45, eps=None, U=8.0):
    """One-orbital dimerised chain (polyene pi model), half filled; atoms on the z axis."""
    z = np.r_[0, np.cumsum([d1 if k % 2 == 0 else d2 for k in range(n - 1)])]
    pos = np.c_[np.zeros(n), np.zeros(n), z]
    hop = {(k, k + 1): [[t1 if k % 2 == 0 else t2]] for k in range(n - 1)}
    eps = np.zeros(n) if eps is None else eps
    return TB(pos, [[[e]] for e in eps], hop, np.ones(n), None, np.full(n, U))
