"""Bethe-zeta (BZ) functional: cavity (tree) reference + loop holonomy corrections,
evaluated on the imaginary-frequency axis.  numpy only.
Convention: H = -A (beta=-1) + diag(eps).  X = H - mu.  Both spins.
  E(N_el) = Tr H - mu (N_orb - N_el) - Tr|X|      (mu in the gap)
  Tr|X|   = (2/pi) int_0^inf dy [ Re log det(iy - X) - N log y ]
"""
import numpy as np, itertools, warnings
np.seterr(all="ignore"); warnings.filterwarnings("ignore")

# ---------------- molecules ----------------
def from_edges(n, edges, t=None, eps=None):
    H = np.zeros((n, n))
    for k, (i, j) in enumerate(edges):
        H[i, j] = H[j, i] = -(1.0 if t is None else t[k])
    if eps is not None: H[np.diag_indices(n)] = eps
    return H
def ring(n, t=None): return from_edges(n, [(i, (i+1) % n) for i in range(n)], t)
def chain(n, delta=0.0, eps=None):
    return from_edges(n, [(i, i+1) for i in range(n-1)], [1+delta if i % 2 == 0 else 1-delta for i in range(n-1)], eps)
def fused(n1, n2):
    """two rings of sizes n1,n2 sharing one bond (0-1)."""
    e = [(i, i+1) for i in range(n1-1)] + [(n1-1, 0)]
    m = n1 + n2 - 2
    e += [(1, n1)] + [(k, k+1) for k in range(n1, m-1)] + [(m-1, 0)]
    return from_edges(m, e)
def naphthalene(): return fused(6, 6)
def azulene(): return fused(5, 7)
def pentalene(): return fused(5, 5)
def fulvene(): return from_edges(6, [(0,1),(1,2),(2,3),(3,4),(4,0),(0,5)])
def styrene(): return from_edges(8, [(i,(i+1)%6) for i in range(6)]+[(0,6),(6,7)])
def biphenyl(phi_deg=0.0):
    e = [(i,(i+1)%6) for i in range(6)] + [(6+i, 6+(i+1)%6) for i in range(6)] + [(0,6)]
    return from_edges(12, e, [1.0]*12 + [np.cos(np.radians(phi_deg))])
def pyridine(hN=0.5):
    H = ring(6); H[0,0] = -hN; return H     # alpha_N = alpha + hN*beta, beta=-1
def two(Ha, Hb):
    n = len(Ha); H = np.zeros((n+len(Hb),)*2); H[:n,:n] = Ha; H[n:,n:] = Hb; return H

def exact(H, nel=None):
    w = np.linalg.eigvalsh(H); n = len(H); nel = n if nel is None else nel
    occ = nel // 2
    E = 2*w[:occ].sum() + (nel % 2)*w[occ]
    mu = 0.5*(w[occ-1] + w[occ]) if nel % 2 == 0 else w[occ]
    return E, mu, w[occ]-w[occ-1]

# ---------------- quadrature ----------------
PWR = 3
DAMP = 0.0
TERM = 1
PSM = 4
def nodes(ny=200, c=1.0):
    """y in (0,inf): y = c (t/(1-t))^p, Gauss-Legendre in t (p=3 tames the log y endpoint)."""
    x, w = np.polynomial.legendre.leggauss(ny); t = 0.5*(x+1); wt = 0.5*w
    p = PWR
    return c*(t/(1-t))**p, wt*c*p*t**(p-1)/(1-t)**(p+1)

# ---------------- cavity / BP ----------------
class BZ:
    def __init__(self, H, mu=0.0, tol=1e-12):
        self.X = H - mu*np.eye(len(H)); self.n = len(H); self.damp = DAMP
        X = self.X
        self.eps = np.diag(X).copy()
        self.de = [(i, j) for i in range(self.n) for j in range(self.n) if i != j and abs(X[i, j]) > tol]
        self.idx = {e: k for k, e in enumerate(self.de)}
        self.rev = np.array([self.idx[(j, i)] for (i, j) in self.de])
        self.src = np.array([i for i, j in self.de]); self.dst = np.array([j for i, j in self.de])
        self.t2 = np.array([X[i, j]**2 for i, j in self.de]); self.t = np.array([X[i, j] for i, j in self.de])
        self.S = np.zeros(self.n); np.add.at(self.S, self.dst, self.t2)   # sum_k t_ik^2
        m = len(self.de)                      # NB[e,f]=t_f^2 if f=(k->i) feeds e=(i->j), k!=j
        self.NB = np.zeros((m, m))
        for a, (i, j) in enumerate(self.de):
            for b2, (k, i2) in enumerate(self.de):
                if i2 == i and k != j: self.NB[a, b2] = self.t2[b2]

    def terminator(self, z):
        """homogeneous Bethe-lattice closure: g = 1/(z-eps_i - S_{i\\j} g)"""
        a = z[None, :] - self.eps[self.src][:, None]
        S = (self.S[self.src] - self.t2)[:, None]
        with np.errstate(all='ignore'):
            sq = np.sqrt(a*a - 4*S + 0j)
            g1 = 2/(a + sq); g2 = 2/(a - sq)
        g = np.where(np.abs(g1) <= np.abs(g2), g1, g2)
        return g

    def terminator2(self, z):
        """period-2 closure: g_i = 1/(a - Sa h), h = 1/(b - Sb g_i); b, Sb = t^2-weighted means over feeders.
        Exact for the infinite dimerised / AB chain."""
        NB = self.NB; Sa = NB.sum(1)
        with np.errstate(all='ignore'):
            ek = np.where(Sa > 0, (NB @ self.eps[self.src])/Sa, 0.0)
            Sb = np.where(Sa > 0, (NB @ (self.S[self.src] - self.t2))/Sa, 0.0)
            a = z[None, :] - self.eps[self.src][:, None]; b = z[None, :] - ek[:, None]
            if TERM == 4:                # alternation ratio rho = (smooth-max feeder t^2 one step out)/(smooth-max feeder t^2 here): degree-neutral
                ind = (NB > 0).astype(float); p = PSM            # smooth-max of feeder t^2 (p-norm ratio)
                den = ind @ self.t2**p
                m = np.where(den > 0, (ind @ self.t2**(p+1))/np.where(den > 0, den, 1), 0.0)
                rho = np.where(Sa*m > 0, (NB @ m)/np.where(Sa*m > 0, Sa*m, 1), 0.0)
                Sb = rho*Sa
            if TERM >= 3: b = a          # hopping alternation only; local-potential (Thomas-Fermi) closure for eps
            Sa = Sa[:, None]; Sb = Sb[:, None]
            B = a*b - Sa + Sb; sq = np.sqrt(B*B - 4*a*b*Sb + 0j)
            sq = np.where((np.conj(B)*sq).real < 0, -sq, sq)      # no cancellation in B+sq
            g1 = 2*b/(B + sq); g2 = (B + sq)/(2*a*Sb)
            ok1 = np.isfinite(g1) & (g1.imag*z.imag[None, :] <= 0); ok2 = np.isfinite(g2) & (g2.imag*z.imag[None, :] <= 0)
            pick1 = ok1 & (~ok2 | (np.abs(g1) <= np.abs(g2)))
            g = np.where(pick1, g1, g2)
        return g

    def sweep(self, g, z):
        return 1.0/(z[None, :] - self.eps[self.src][:, None] - self.NB @ g)

    def messages(self, z, T=None, maxit=20000, tol=1e-13):
        g = self.terminator2(z) if TERM >= 2 else self.terminator(z)
        if T is not None:
            for _ in range(T): g = (1-self.damp)*self.sweep(g, z) + self.damp*g
            return g
        for it in range(maxit):
            gn = self.sweep(g, z)
            if np.max(np.abs(gn-g)) < tol: return gn
            g = gn
        return g

    def bethe(self, g, z):
        """log Z_BP(z) - N log z  (stationary in g at the fixed point)"""
        A = np.zeros((self.n, g.shape[1]), complex)
        np.add.at(A, self.dst, self.t2[:, None]*g)
        site = np.log1p(-(self.eps[:, None] + A)/z[None, :]).sum(0)
        und = self.src < self.dst
        bond = np.log1p(-self.t2[und, None]*g[und]*g[self.rev[und]]).sum(0)
        return site - bond

    # non-backtracking operator and loops
    def R(self, g):
        m = len(self.de); r = self.t[:, None]*g
        M = np.zeros((g.shape[1], m, m), complex)
        for a, (i, j) in enumerate(self.de):
            for b, (j2, k) in enumerate(self.de):
                if j2 == j and k != i: M[:, a, b] = r[b]
        return M
    def zeta_exact(self, g):
        M = self.R(g); m = M.shape[1]
        s, ld = np.linalg.slogdet(np.eye(m)[None] - M)
        return ld + np.log(s)
    def cycles(self, lmax=None):
        """all simple cycles (as vertex tuples, one orientation), brute-force DFS; small graphs only."""
        adj = {i: [] for i in range(self.n)}
        for i, j in self.de: adj[i].append(j)
        out = []
        def dfs(start, path, seen):
            v = path[-1]
            for w in adj[v]:
                if w == start and len(path) > 2 and path[1] < path[-1]: out.append(tuple(path))
                elif w > start and w not in seen and (lmax is None or len(path) < lmax):
                    dfs(start, path+[w], seen | {w})
        for s in range(self.n): dfs(s, [s], {s})
        return out
    def loop_term(self, g, cyc):
        """sum over given simple cycles, both orientations, of log(1 - holonomy)"""
        r = self.t[:, None]*g; tot = 0
        for c in cyc:
            L = len(c)
            wf = np.prod([r[self.idx[(c[k], c[(k+1) % L])]] for k in range(L)], axis=0)
            wb = np.prod([r[self.idx[(c[(k+1) % L], c[k])]] for k in range(L)], axis=0)
            tot = tot + np.log(1-wf) + np.log(1-wb)
        return tot

def trabs(H, mu=0.0, T=None, loops='exact', ny=200, c=1.0, lmax=None, cyc=None, parts=False):
    """BZ estimate of Tr|H-mu|.  loops: None | 'exact' (zeta det) | 'cycles' (simple cycles up to lmax, or given list)"""
    b = BZ(H, mu); y, w = nodes(ny, c); z = 1j*y
    g = b.messages(z, T)
    f = b.bethe(g, z).real
    tree = 2/np.pi*np.sum(w*f)
    if loops is None: lp = 0.0
    elif loops == 'exact': lp = 2/np.pi*np.sum(w*b.zeta_exact(g).real)
    else:
        cyc = b.cycles(lmax) if cyc is None else cyc
        lp = 2/np.pi*np.sum(w*np.real(b.loop_term(g, cyc))) if cyc else 0.0
    return (tree, lp) if parts else tree + lp

def energy(H, nel=None, mu=None, **kw):
    n = len(H); nel = n if nel is None else nel
    if mu is None: mu = exact(H, nel)[1]
    return np.trace(H) - mu*(n-nel) - trabs(H, mu, **kw)

def trabs_exact(H, mu=0.0): return np.abs(np.linalg.eigvalsh(H - mu*np.eye(len(H)))).sum()
