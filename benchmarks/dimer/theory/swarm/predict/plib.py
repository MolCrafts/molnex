"""Predictability test of the sparse Lyapunov certificate. numpy only.
Energies: both spins, eV.  E(Lam) = Tr X - G(Lam) + mu*Ne  <= E_exact,  X = H - mu.
Pattern "bond": atom blocks + bonded-pair blocks. Lam is optimised directly as a sparse symmetric matrix (gauge free)."""
import numpy as np
KCAL = 23.0605
MU = -9.0
ONS = {'C': (-17.5, -9.0), 'O': (-29.0, -14.0), 'H': (-13.6,)}
NVAL = {'C': 4, 'O': 6, 'H': 1}
HEAVY = dict(ss=-5.0, sp=4.7, pps=5.5, ppp=-1.55, r0=1.34)       # C-C and C-O (toy)
XH = {'C': dict(ss=-6.5, sp=-6.2, r0=1.09), 'O': dict(ss=-6.5, sp=-6.2, r0=0.96)}

def build(species, xyz, bonds):
    """orthogonal sp TB, listed bonds only, Harrison (r0/r)^2 scaling. Same as geom/spmodel at r=r0."""
    blocks = []; k = 0
    for s in species:
        m = 1 if s == 'H' else 4; blocks.append(list(range(k, k + m))); k += m
    H = np.zeros((k, k)); xyz = np.asarray(xyz, float)
    for s, b in zip(species, blocks):
        H[b[0], b[0]] = ONS[s][0]
        for a in b[1:]: H[a, a] = ONS[s][1]
    for i, j in bonds:
        if species[i] == 'H': i, j = j, i
        l = xyz[j] - xyz[i]; r = np.linalg.norm(l); l = l / r; bi, bj = blocks[i], blocks[j]
        if species[j] == 'H':
            p = XH[species[i]]; f = (p['r0'] / r)**2; B = np.zeros((4, 1)); B[0, 0] = p['ss'] * f; B[1:, 0] = p['sp'] * f * l
        else:
            p = HEAVY; f = (p['r0'] / r)**2; B = np.zeros((4, 4)); B[0, 0] = p['ss']
            B[0, 1:] = p['sp'] * l; B[1:, 0] = -p['sp'] * l
            B[1:, 1:] = np.outer(l, l) * (p['pps'] - p['ppp']) + np.eye(3) * p['ppp']; B *= f
        H[np.ix_(bi, bj)] = B; H[np.ix_(bj, bi)] = B.T
    return H, blocks

def nelec(species): return sum(NVAL[s] for s in species)

def exact(H, ne, mu=MU):
    w = np.linalg.eigvalsh(H); nocc = ne // 2
    assert (w < mu).sum() == nocc, "mu not in gap: %d vs %d" % ((w < mu).sum(), nocc)
    return 2 * w[:nocc].sum(), min(mu - w[nocc - 1], w[nocc] - mu)

def mask_of(blocks, bonds, n, pair=True):
    m = np.zeros((n, n), bool)
    for b in blocks: m[np.ix_(b, b)] = True
    if pair:
        for i, j in bonds: m[np.ix_(blocks[i], blocks[j])] = True; m[np.ix_(blocks[j], blocks[i])] = True
    return m

def G_U(X, Lam):
    l, V = np.linalg.eigh(Lam)
    if l[0] <= 1e-9: return np.inf, None
    Xt = V.T @ X @ V; Ut = 2 * Xt / (l[:, None] + l[None, :])
    return 0.5 * l.sum() + 0.5 * (Xt * Ut).sum(), V @ Ut @ V.T

def energy(H, Lam, ne, mu=MU):
    X = H - mu * np.eye(len(H)); return np.trace(X) - G_U(X, Lam)[0] + mu * ne

def psqrt(A):
    w, v = np.linalg.eigh((A + A.T) / 2); return (v * np.sqrt(w.clip(1e-12))) @ v.T

def lam_atom0(X, blocks):
    M = X @ X; L = np.zeros_like(X)
    for b in blocks: L[np.ix_(b, b)] = psqrt(M[np.ix_(b, b)])
    return L

TAU = 1e-3   # log-det gauge (central path): minimise F = G(Lam) - TAU*logdet(Lam) over the pattern. Unique, interior, smooth.

def grad_hess(X, Lam, idx, hess=True, tau=0.0):
    """F = G - tau*logdet, gradient and Hessian w.r.t. the independent entries idx (i<=j) of symmetric Lam. Returns F, g, Hess, G."""
    n = len(X); l, V = np.linalg.eigh(Lam); D = l[:, None] + l[None, :]
    Xt = V.T @ X @ V; Ut = 2 * Xt / D; G = 0.5 * l.sum() + 0.5 * (Xt * Ut).sum()
    Gm = V @ (0.5 * (np.eye(n) - Ut @ Ut) - tau * np.diag(1 / l)) @ V.T
    wgt = np.where(idx[:, 0] == idx[:, 1], 1.0, 2.0); g = wgt * Gm[idx[:, 0], idx[:, 1]]
    F = G - tau * np.log(l).sum()
    if not hess: return F, g, None, G
    Vi = V[idx[:, 0]]; Vj = V[idx[:, 1]]                      # (K,n)
    Et = Vi[:, :, None] * Vj[:, None, :]; Et = Et + Et.transpose(0, 2, 1); Et[idx[:, 0] == idx[:, 1]] *= 0.5
    dU = -(Et @ Ut + Ut @ Et) / D; dG = -0.5 * (dU @ Ut + Ut @ dU) + tau * Et / (l[:, None] * l[None, :])
    dGm = V @ dG @ V.T                                                     # (K,n,n)
    Hs = wgt[:, None] * dGm[:, idx[:, 0], idx[:, 1]].T
    return F, g, 0.5 * (Hs + Hs.T), G

def tri_idx(mask): return np.argwhere(np.triu(mask))

def to_mat(d, idx, n):
    Dm = np.zeros((n, n)); Dm[idx[:, 0], idx[:, 1]] = d; Dm[idx[:, 1], idx[:, 0]] = d; return Dm

def Fval(X, Lam, tau):
    l, V = np.linalg.eigh(Lam)
    if l[0] <= 1e-12: return np.inf
    Xt = V.T @ X @ V; return 0.5 * l.sum() + ((Xt * Xt) / (l[:, None] + l[None, :])).sum() - tau * np.log(l).sum()

def newton(X, Lam, idx, tau, tol=1e-9, maxit=200, verbose=False):
    n = len(X)
    for it in range(maxit):
        F, g, Hs, G = grad_hess(X, Lam, idx, tau=tau)
        if np.abs(g).max() < tol: break
        w, Q = np.linalg.eigh(Hs); w = np.maximum(w, 1e-12 * w[-1]); d = -Q @ ((Q.T @ g) / w); Dm = to_mat(d, idx, n); t = 1.0; sl = g @ d
        while t > 1e-12:
            if Fval(X, Lam + t * Dm, tau) <= F + 1e-4 * t * sl + 1e-13 * abs(F): break
            t *= 0.5
        if verbose: print(it, F, np.abs(g).max(), t)
        if t <= 1e-12: break
        Lam = Lam + t * Dm
    return Lam, it

def solve(X, mask, Lam0=None, blocks=None, tol=1e-9, tau=None, verbose=False):
    """central-path Newton. returns Lam, G(Lam), niter, Hessian of F, max|grad F|"""
    tau = TAU if tau is None else tau; idx = tri_idx(mask); nit = 0
    if Lam0 is None:
        Lam = lam_atom0(X, blocks)
        for t in [x for x in (1.0, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6) if x > tau * 1.001]:
            Lam, it = newton(X, Lam, idx, t, tol=1e-6, verbose=verbose); nit += it
    else: Lam = Lam0.copy()
    Lam, it = newton(X, Lam, idx, tau, tol=tol, verbose=verbose); nit += it
    F, g, Hs, G = grad_hess(X, Lam, idx, tau=tau)
    return Lam, G, nit, Hs, np.abs(g).max()

# ---------------- geometries ----------------
def unit(v): return v / np.linalg.norm(v)
def place(a, b, c, r, ang, dih):
    bc = unit(c - b); n = unit(np.cross(b - a, bc)); m = np.cross(n, bc); ang, dih = np.radians(ang), np.radians(dih)
    return c + r * (-bc * np.cos(ang) + m * np.sin(ang) * np.cos(dih) + n * np.sin(ang) * np.sin(dih))
def rotmat(axis, ang):
    k = unit(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

def ethylene(phi=0.0, rcc=1.34, rch=1.09, hch=120.0, hch2=None, rch1=None):
    """C along z; phi twists the CH2 on C2. hch2: HCH on C2 (default = hch); rch1: one C1-H length."""
    out = [np.zeros(3), np.array([0, 0, rcc])]
    for c, sgn, ph, ang in ((0, 1, 0.0, hch), (1, -1, np.radians(phi), hch if hch2 is None else hch2)):
        a = np.radians(ang / 2)
        for s in (1, -1):
            d = np.array([s * np.sin(a) * np.cos(ph), s * np.sin(a) * np.sin(ph), -sgn * np.cos(a)])
            r = rch1 if (rch1 is not None and c == 0 and s == 1) else rch
            out.append(out[c] + r * d)
    return ['C', 'C', 'H', 'H', 'H', 'H'], np.array(out), [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]

def butadiene(tau=180.0, r1=1.34, r2=1.46, rch=1.09):
    c2 = np.zeros(3); c3 = np.array([r2, 0, 0.]); d = np.array([0, 1., 0])
    c1 = place(d + c3, c3, c2, r1, 120, 0.0); c4 = place(c1, c2, c3, r1, 120, tau)
    h2 = c2 - rch * unit(unit(c1 - c2) + unit(c3 - c2)); h3 = c3 - rch * unit(unit(c4 - c3) + unit(c2 - c3))
    h1a = place(c3, c2, c1, rch, 120, 0.0); h1b = place(c3, c2, c1, rch, 120, 180.0)
    h4a = place(c2, c3, c4, rch, 120, 0.0); h4b = place(c2, c3, c4, rch, 120, 180.0)
    return ['C'] * 4 + ['H'] * 6, np.array([c1, c2, c3, c4, h1a, h1b, h2, h3, h4a, h4b]), \
        [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (1, 6), (2, 7), (3, 8), (3, 9)]

def propene(phi=0.0, tau=0.0):
    """H2C1=C2H-C3H3; phi = twist of the C=C, tau = methyl rotation."""
    c2 = np.zeros(3); c1 = np.array([1.34, 0, 0]); c3 = 1.50 * np.array([np.cos(np.radians(120)), np.sin(np.radians(120)), 0])
    h2 = c2 - 1.09 * unit(unit(c1 - c2) + unit(c3 - c2))
    h1a = place(c3, c2, c1, 1.09, 120, phi); h1b = place(c3, c2, c1, 1.09, 120, 180.0 + phi)
    hm = [place(c1, c2, c3, 1.09, 109.47, tau + k) for k in (0.0, 120.0, 240.0)]
    return ['C'] * 3 + ['H'] * 6, np.array([c1, c2, c3, h1a, h1b, h2] + hm), [(0, 1), (1, 2), (0, 3), (0, 4), (1, 5), (2, 6), (2, 7), (2, 8)]

def formaldehyde(wag=0.0, rco=1.21):
    c = np.zeros(3); o = np.array([rco, 0, 0.]); w = np.radians(wag); hs = []
    for s in (1, -1):
        d = np.array([np.cos(np.radians(122)), s * np.sin(np.radians(122)), 0]); d = rotmat(np.array([0, 1., 0]), w) @ d; hs.append(c + 1.09 * d)
    return ['C', 'O', 'H', 'H'], np.array([c, o] + hs), [(0, 1), (0, 2), (0, 3)]

def methanol(tau=180.0):
    c = np.zeros(3); o = np.array([1.43, 0, 0.]); t = np.radians(109.47)
    hm = [c + 1.09 * np.array([np.cos(t), np.sin(t) * np.cos(np.radians(a)), np.sin(t) * np.sin(np.radians(a))]) for a in (0., 120., 240.)]
    ho = place(hm[0], c, o, 0.96, 108.5, tau)
    return ['C', 'O', 'H', 'H', 'H', 'H'], np.array([c, o] + hm + [ho]), [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)]

def polyene(m, twist_end=0.0):
    """all-trans C_m H_{m+2}, planar; twist_end rotates the terminal CH2 on C0 about C0-C1 (deg)."""
    C = [np.zeros(3)]
    for k in range(1, m):
        r = 1.34 if k % 2 == 1 else 1.46; a = np.radians(30 if k % 2 == 1 else -30); C.append(C[-1] + r * np.array([np.cos(a), np.sin(a), 0]))
    Hs = []; bonds = [(k, k + 1) for k in range(m - 1)]
    def add(c, p): Hs.append(p); bonds.append((c, m + len(Hs) - 1))
    R = rotmat(C[1] - C[0], np.radians(twist_end)); zref = np.array([0, 0, 1.])
    u = unit(C[1] - C[0])
    for s in (1, -1): add(0, C[0] + 1.09 * (R @ (rotmat(zref, np.radians(s * 120)) @ u)))
    for k in range(1, m - 1): add(k, C[k] - 1.09 * unit(unit(C[k - 1] - C[k]) + unit(C[k + 1] - C[k])))
    u = unit(C[m - 2] - C[m - 1])
    for s in (1, -1): add(m - 1, C[m - 1] + 1.09 * (rotmat(zref, np.radians(s * 120)) @ u))
    return ['C'] * m + ['H'] * len(Hs), np.array(C + Hs), bonds

def alkane(m, tau_end=0.0, rcc=1.53):
    """zigzag C_m H_{2m+2}; tau_end rotates the methyl on C0 (deg)."""
    a = np.radians(90 - 109.47 / 2); C = [np.zeros(3)]
    for k in range(1, m): C.append(C[-1] + rcc * np.array([np.cos(a), (1 if k % 2 else -1) * np.sin(a), 0]))
    Hs = []; bonds = [(k, k + 1) for k in range(m - 1)]
    def add(c, p): Hs.append(p); bonds.append((c, m + len(Hs) - 1))
    for dih in (180.0, 60.0, -60.0): add(0, place(C[2], C[1], C[0], 1.09, 109.47, dih + tau_end))
    hb = np.radians(109.47 / 2)
    for k in range(1, m - 1):
        b = -unit(unit(C[k - 1] - C[k]) + unit(C[k + 1] - C[k]))
        for s in (1, -1): add(k, C[k] + 1.09 * (b * np.cos(hb) + s * np.array([0, 0, 1.]) * np.sin(hb)))
    for dih in (180.0, 60.0, -60.0): add(m - 1, place(C[m - 3], C[m - 2], C[m - 1], 1.09, 109.47, dih))
    return ['C'] * m + ['H'] * len(Hs), np.array(C + Hs), bonds

class Sys:
    """one geometry: H, X, exact energy, optimal bond-pattern certificate."""
    def __init__(self, sp, xyz, bonds, mu=MU, opt=True, Lam0=None, pair=True, tau=None):
        self.sp, self.xyz, self.bonds = sp, np.asarray(xyz, float), bonds
        self.H, self.blocks = build(sp, xyz, bonds); self.n = len(self.H); self.ne = nelec(sp); self.mu = mu
        self.X = self.H - mu * np.eye(self.n); self.Eex, self.gap = exact(self.H, self.ne, mu)
        self.mask = mask_of(self.blocks, bonds, self.n, pair); self.idx = tri_idx(self.mask)
        if opt:
            self.Lam, self.G, self.nit, self.Hs, self.gmax = solve(self.X, self.mask, Lam0, self.blocks, tau=tau)
            self.E = np.trace(self.X) - self.G + mu * self.ne
    def Eof(self, Lam):
        return np.trace(self.X) - G_U(self.X, Lam)[0] + self.mu * self.ne
    def blk(self, M, i, j): return M[np.ix_(self.blocks[i], self.blocks[j])]

def jitter(sp, xyz, bonds, sigma, rng):
    return sp, xyz + sigma * rng.standard_normal(xyz.shape), bonds
