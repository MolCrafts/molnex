"""Matrix-valued (sp-block) BZ cavity functional with on-site response.  numpy/scipy only.

X = H + V - mu.  Tr|X| = (2/pi) int_0^inf dy Re[ F_B(iy) (+ F_loop) ],
  messages  g_{i->j}(z) = [z - D_i - sum_{k != j} h_ik g_{k->i} h_ki]^-1          (d_i x d_i, complex symmetric)
  F_B       = sum_i log det[(z - D_i - sum_k h_ik g_{k->i} h_ki)/z] - sum_bonds log det(1 - g_{i->j} h_ij g_{j->i} h_ji)
  start     'sqrt': g = surface Green's function of the homogeneous half chain  g = (a - B g B)^-1,
            B = (sum_{k != j} h_ik h_ki)^(1/2), a = z - D_i   (matrix version of the deloc closure; Sancho-Rubio decimation)
            'bare': g = (z - D_i)^-1 (depth-T truncated cover tree)
  T synchronous sweeps; T=None -> iterate to the fixed point.
E (both spins) = Tr(H+V) - mu (N_orb - N_el) - Tr|X|.

Two on-site density matrices (per spin):
  PG_i = 1/2 + (1/pi) int dy Re G_ii(iy),  G_ii = [z - D_i - sum_k h g h]^-1      (explicit derivative at frozen messages)
  PE_i = (1/2) dE/dV_i                     (total derivative; reverse mode through closure and sweeps)
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "response"))
import core
from core import KE

def nodes(ny=96, c=10.0, p=3):
    x, w = np.polynomial.legendre.leggauss(ny); t = 0.5 * (x + 1); wt = 0.5 * w
    return c * (t / (1 - t)) ** p, wt * c * p * t ** (p - 1) / (1 - t) ** (p + 1)

def psd_sqrt(W):
    w, U = np.linalg.eigh(W); return (U * np.sqrt(w.clip(0))) @ U.T

inv = np.linalg.inv
def T_(x): return np.swapaxes(x, -1, -2)

def relog1m(Q):
    """Re log det(1 - Q) without cancellation for small Q: 1/2 log det(1 - Q - Q^H + Q Q^H)."""
    small = np.abs(Q).reshape(len(Q), -1).max(1) < 0.3
    Qs = np.where(small[:, None, None], Q, 0.0)
    Qh = np.conj(T_(Qs)); K = -(Qs + Qh) + Qs @ Qh
    r1 = 0.5 * np.log1p(np.linalg.eigvalsh(K)).sum(-1)
    r2 = np.linalg.slogdet(np.eye(Q.shape[-1]) - np.where(small[:, None, None], 0.0, Q))[1]
    return np.where(small, r1, r2)

def closure(a, B, nit=80, tol=1e-15):
    """surface GF of half chain: on-site (z - a), hopping B (real symmetric). a: (ny,d,d)."""
    if np.abs(B).max() < 1e-14: return inv(a)
    es = a.copy(); e = a.copy(); al = np.broadcast_to(B, a.shape).astype(complex)
    for _ in range(nit):
        gi = inv(e); aga = al @ gi @ al
        es = es - aga; e = e - 2 * aga; al = aga
        # NB alpha = beta because B is symmetric and everything is complex symmetric
        if np.abs(al).max() < tol: break
    return inv(es)

class MBZ:
    Y0 = 1e-5
    def __init__(self, eps, hop, nel, mu, ny=96, c=10.0, start="sqrt"):
        self.eps = [np.atleast_2d(np.asarray(e, float)) for e in eps]; self.na = len(self.eps)
        self.dims = [len(e) for e in self.eps]; self.nel = float(nel); self.mu = mu; self.start = start
        self.hop = {k: np.asarray(v, float) for k, v in hop.items()}
        self.de = sorted(self.hop); self.idx = {e: k for k, e in enumerate(self.de)}
        self.rev = [self.idx[(j, i)] for (i, j) in self.de]
        self.into = [[self.idx[(k, i)] for (k, i2) in self.de if i2 == i] for i in range(self.na)]
        self.out = [[self.idx[(i, j)] for (i2, j) in self.de if i2 == i] for i in range(self.na)]
        self.B = []
        for (i, j) in self.de:
            W = np.zeros((self.dims[i],) * 2)
            for f in self.into[i]:
                k = self.de[f][0]
                if k != j: W += self.hop[(i, k)] @ self.hop[(i, k)].T
            self.B.append(psd_sqrt(W) if start == "sqrt" else np.zeros_like(W))
        self.y, self.w = nodes(ny, c)

    @classmethod
    def from_tb(cls, tb, mu, **kw):
        return cls(tb.eps, tb.hop, tb.nval.sum(), mu, **kw)

    # ---- forward
    def _sweep(self, a, g):
        new = [None] * len(self.de)
        for i in range(self.na):
            c = {f: self.hop[(i, self.de[f][0])] @ g[f] @ self.hop[(i, self.de[f][0])].T for f in self.into[i]}
            for e in self.out[i]:      # explicit exclusion (no subtract-and-add-back: messages can be huge at small y)
                A = a[i]
                for f in self.into[i]:
                    if f != self.rev[e]: A = A - c[f]
                new[e] = inv(A)
        return new

    def zeta(self, g):
        """Re log det(1 - R), R = matrix-valued non-backtracking operator: block [(i->j),(j->k)] = g_{j->k} h_jk for k != i
        (edge (i->j) carries the orbital space of its head j)."""
        dm = [self.dims[j] for (i, j) in self.de]; off = np.r_[0, np.cumsum(dm)]; ny = len(self.y)
        R = np.zeros((ny, off[-1], off[-1]), complex)
        for a, (i, j) in enumerate(self.de):
            for b in self.out[j]:
                k = self.de[b][1]
                if k != i: R[:, off[a]:off[a + 1], off[b]:off[b + 1]] = g[b] @ self.hop[(j, k)]
        return np.linalg.slogdet(np.eye(off[-1])[None] - R)[1]

    def run(self, V=None, T=None, mu=None, grad=True, maxit=400, tol=1e-13, loops=False, damp=0.0):
        mu = self.mu if mu is None else mu
        z = 1j * self.y; ny = len(z)
        D = [self.eps[i] + (0 if V is None else V[i]) - mu * np.eye(self.dims[i]) for i in range(self.na)]
        a = [z[:, None, None] * np.eye(d) - Di for d, Di in zip(self.dims, D)]
        # closure evaluated at z = i max(y, Y0): the decimation loses accuracy for y -> 0 in metallic closures (weights there are < 1e-5)
        zc = 1j * np.maximum(self.y, self.Y0)
        ac = [zc[:, None, None] * np.eye(d) - Di for d, Di in zip(self.dims, D)]
        lev = [[closure(ac[self.de[e][0]], self.B[e]) for e in range(len(self.de))]]
        conv = T is None
        if conv:
            for it in range(maxit):
                g = self._sweep(a, lev[-1])
                if damp: g = [(1 - damp) * x + damp * y0 for x, y0 in zip(g, lev[-1])]
                dlt = max((np.abs(x - y0) / (1 + np.abs(x))).max() for x, y0 in zip(g, lev[-1])) if g else 0.0
                lev = [g]
                if dlt < tol or (it > 2 * self.na and len(self.de) // 2 < self.na): break
            self.dlt = dlt
            self.nsweep = it + 1
        else:
            for _ in range(T): lev.append(self._sweep(a, lev[-1]))
        g = lev[-1]; self.gl = g
        f = np.zeros(ny); G = []
        for i in range(self.na):
            Sg = np.broadcast_to(D[i], a[i].shape).astype(complex)
            for fi in self.into[i]:
                h = self.hop[(i, self.de[fi][0])]; Sg = Sg + h @ g[fi] @ h.T
            f += relog1m(Sg / z[:, None, None])
            G.append(inv(a[i] - Sg + D[i]))
        Minv = {}
        for e, (i, j) in enumerate(self.de):
            if i < j:
                h = self.hop[(i, j)]
                Q = g[e] @ h @ g[self.rev[e]] @ h.T
                f -= relog1m(Q); Minv[e] = inv(np.eye(self.dims[i]) - Q)
        if loops: f += self.zeta(g); grad = False
        trabs = 2 / np.pi * np.sum(self.w * f)
        norb = sum(self.dims)
        E = sum(np.trace(Di) for Di in D) + mu * norb - mu * (norb - self.nel) - trabs
        res = dict(E=E, trabs=trabs, mu=mu)
        wq = self.w[:, None, None] / np.pi
        res["PG"] = [0.5 * np.eye(d) + (wq * Gi.real).sum(0) for d, Gi in zip(self.dims, G)]
        if not grad: return res
        if conv:
            res["PE"] = res["PG"]
        else:
            ab = [Gi.copy() for Gi in G]
            gb = [None] * len(self.de)
            for i in range(self.na):
                for fi in self.into[i]:
                    h = self.hop[(i, self.de[fi][0])]; gb[fi] = -T_(h) @ G[i] @ h
            for e, (i, j) in enumerate(self.de):
                if i < j:
                    h = self.hop[(i, j)]; r = self.rev[e]
                    gb[e] = gb[e] + T_(h @ g[r] @ h.T @ Minv[e])
                    gb[r] = gb[r] + T_(h.T @ Minv[e] @ g[e] @ h)
            for t in range(len(lev) - 1, 0, -1):
                gt = lev[t]; prev = [None] * len(self.de)
                for i in range(self.na):
                    Ab = {e: -T_(gt[e]) @ gb[e] @ T_(gt[e]) for e in self.out[i]}
                    for e in self.out[i]: ab[i] = ab[i] + Ab[e]
                    for fi in self.into[i]:
                        h = self.hop[(i, self.de[fi][0])]
                        tot = sum(Ab[e] for e in self.out[i] if e != self.rev[fi]) if len(self.out[i]) > 1 else np.zeros_like(ab[i])
                        prev[fi] = -T_(h) @ tot @ h
                gb = prev
            g0 = lev[0]
            for e, (i, j) in enumerate(self.de):
                c = -T_(g0[e]) @ gb[e] @ T_(g0[e]); B = self.B[e]; d = self.dims[i]
                if np.abs(B).max() > 1e-14:
                    M = B @ g0[e]; Mt = T_(M)
                    K = np.eye(d * d) - np.einsum("yab,ycd->yacbd", Mt, Mt).reshape(ny, d * d, d * d)
                    c = np.linalg.solve(K, c.reshape(ny, d * d, 1)).reshape(ny, d, d)
                ab[i] = ab[i] + c
            res["PE"] = [0.5 * np.eye(d) + (wq * 0.5 * (x + T_(x)).real).sum(0) for d, x in zip(self.dims, ab)]
        return res

    def energy(self, V=None, T=None, mu=None):
        return self.run(V, T, mu, grad=False)["E"]

    def npop(self, V=None, T=None, mu=None, key="PE"):
        return np.array([2 * np.trace(p) for p in self.run(V, T, mu)[key]])

    def canonical_mu(self, V=None, T=None, lo=None, hi=None):
        from scipy.optimize import brentq
        f = lambda m: self.npop(V, T, m).sum() - self.nel
        return brentq(f, lo, hi, xtol=1e-12)

def exact_info(tb, V=None):
    """HOMO, LUMO, mid-gap of the exact TB model (canonical filling)."""
    w = np.linalg.eigvalsh(tb.H(V)); no = int(round(tb.nval.sum() / 2))
    return w[no - 1], w[no], 0.5 * (w[no - 1] + w[no])

def scalarV(tb, v, Vext=None):
    return [(0 if Vext is None else Vext[i]) + v[i] * np.eye(tb.dims[i]) for i in range(tb.na)]

class BZfun:
    """band(V) -> (E, [P_i]) wrapper (same interface as core.Exact / core.Pinch).  key: 'PE' or 'PG'.
    mu: fixed number, or 'can' (canonical: N(mu)=N_el solved inside the bracket)."""
    def __init__(self, tb, T, mu, key="PE", bracket=None, **kw):
        self.tb = tb; self.T = T; self.key = key; self.can = isinstance(mu, str); self.bracket = bracket
        self.b = MBZ.from_tb(tb, 0.0 if self.can else mu, **kw); self.name = "BZ T=%s" % T
    def band(self, V):
        mu = self.b.canonical_mu(V, self.T, *self.bracket) if self.can else None
        r = self.b.run(V, self.T, mu); self.last = r
        return r["E"], r[self.key]

class SCC:
    """Stationary SCC functional  E(dn) = E_band[Vext + J dn] - (J dn).nval - 1/2 dn J dn ;  dE/d(dn) = J (n_out - nval - dn)."""
    def __init__(self, fun, J=None):
        self.fun = fun; self.tb = fun.tb; self.J = J
    def pops(self, P): return np.array([2 * np.trace(p) for p in P])
    def out(self, dn, Vext=None):
        tb = self.tb
        E, P = self.fun.band(scalarV(tb, self.J @ dn, Vext))
        return E - (self.J @ dn) @ tb.nval - 0.5 * dn @ self.J @ dn, P
    def resid(self, dn, Vext=None):
        E, P = self.out(dn, Vext); return self.pops(P) - self.tb.nval - dn
    def jac(self, dn, Vext=None, h=1e-5):
        n = len(dn); Jm = np.zeros((n, n))
        for k in range(n):
            e = np.zeros(n); e[k] = h
            Jm[:, k] = (self.resid(dn + e, Vext) - self.resid(dn - e, Vext)) / (2 * h)
        return Jm
    def solve(self, Vext=None, guess=None, tol=1e-11, maxit=30, hist=False):
        tb = self.tb; Vext = tb.zeroV() if Vext is None else Vext
        if self.J is None:
            E, P = self.fun.band(Vext); return E, P, self.pops(P) - tb.nval
        dn = np.zeros(tb.na) if guess is None else guess.copy(); H = []
        Jm = getattr(self, "Jm", None)
        for it in range(maxit):
            r = self.resid(dn, Vext); H.append(np.abs(r).max())
            if H[-1] < tol: break
            if Jm is None or (it > 0 and H[-1] > 0.2 * H[-2]): Jm = self.jac(dn, Vext); self.Jm = Jm
            dn = dn - np.linalg.solve(Jm, r)
        self.hist = H; self.nit = it
        E, P = self.out(dn, Vext)
        return E, P, self.pops(P) - tb.nval
    def polarizability(self, h=2e-3):
        tb = self.tb; E0, P0, dn0 = self.solve(); a = np.zeros((3, 3)); aE = np.zeros(3)
        for k in range(3):
            F = np.zeros(3); F[k] = h
            Ep, Pp, dp = self.solve(tb.fieldV(F), dn0); Em, Pm, dm = self.solve(tb.fieldV(-F), dn0)
            a[:, k] = (tb.dipole(Pp) - tb.dipole(Pm)) / (2 * h)
            aE[k] = -(Ep - 2 * E0 + Em) / h ** 2
        self.alphaE = aE     # -d2E/dF2 (energy definition)
        return a, tb.dipole(P0), -dn0, E0

def combine(A, B, shift, epsB=0.0):
    """two TB models as one (no hopping between them); B displaced by `shift`, its on-site energies shifted by epsB."""
    hop = {k: v for k, v in A.hop.items() if k[0] < k[1]}
    hop.update({(i + A.na, j + A.na): v for (i, j), v in B.hop.items() if i < j})
    return core.TB(np.r_[A.pos, B.pos + np.asarray(shift, float)], A.eps + [e + epsB * np.eye(len(e)) for e in B.eps], hop,
                   np.r_[A.nval, B.nval], list(A.dip) + list(B.dip), np.r_[A.U, B.U])

def shifted(B, epsB):
    return core.TB(B.pos, [e + epsB * np.eye(len(e)) for e in B.eps], {k: v for k, v in B.hop.items() if k[0] < k[1]}, B.nval, B.dip, B.U)

def mu_balance(tb, T, lo, hi, yb=0.05, V=None, start="sqrt"):
    """cheap interior point of the gap from ONE frequency node: root of sum_i Tr Re G_ii(i yb; mu) = 0
    (exact H: d/dmu sum_n log|eps_n - mu| = 0, unique in the gap)."""
    from scipy.optimize import brentq
    b = MBZ.from_tb(tb, 0.0, ny=2, start=start); b.y = np.array([yb]); b.w = np.array([1.0])
    f = lambda m: sum(np.trace(p) - 0.5 * len(p) for p in b.run(V, T, m, grad=False)["PG"])
    return brentq(f, lo, hi, xtol=1e-10)
