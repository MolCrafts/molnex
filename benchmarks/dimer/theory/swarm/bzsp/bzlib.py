"""Matrix-valued BZ functional (cavity recursion on the imaginary axis + ring holonomies).
Blocks = atoms (any dimension).  M(z) = z S - X,  X = H - mu S,  z = i y.
  messages   g_{i->j} = [M_ii - sum_{k != j} M_ik g_{k->i} M_ki]^{-1}
  tree part  F_B = sum_i log det(M_ii - sum_k M_ik g_{k->i} M_ki) - sum_{bonds} log det(1 - M_ij g_{j->i} M_ji g_{i->j})
  ring part  sum_{rings, 2 orientations} log det(1 - prod_k g_{c_k->c_k+1} (-M_{c_k c_k+1}))
  Tr|x|  = (2/pi) int_0^inf dy [Re F(iy) - N log y - L_inf],  x = eigenvalues of S^-1 X
  E(Nel) = 2 sum_occ e = Tr x - Tr|x| + mu Nel
  L_inf (= log det S) and Tr x (= Tr S^-1 X) come from one extra node at huge y with the same messages rule.
"""
import numpy as np, itertools
np.seterr(all='ignore')

def nodes(ny=200, c=1.0, p=3):
    x, w = np.polynomial.legendre.leggauss(ny); t = 0.5*(x+1); wt = 0.5*w
    return c*(t/(1-t))**p, wt*c*p*t**(p-1)/(1-t)**(p+1)

def exact_E(H, S, nel):
    if S is None: w = np.linalg.eigvalsh(H)
    else:
        from scipy.linalg import eigh; w = eigh(H, S, eigvals_only=True)
    occ = nel//2
    return 2*w[:occ].sum(), 0.5*(w[occ-1]+w[occ]) if occ < len(w) else w[-1]+1.0, w

def _sl(s, a):   # slogdet -> (log|det|, phase angle)
    sg, ld = np.linalg.slogdet(a); return ld, np.angle(sg)

class Cav:
    def __init__(self, H, S, blocks, mu, edges=None, tol=1e-10, delta=1e-10):
        self.bl = [np.asarray(b) for b in blocks]; n = self.n = len(blocks); self.N = len(H)
        self.orth = S is None
        Sm = np.eye(self.N) if S is None else S
        self.X = H - mu*Sm; self.S = Sm; self.delta = delta
        blk = lambda A, i, j: A[np.ix_(self.bl[i], self.bl[j])]
        if edges is None:
            edges = [(i, j) for i in range(n) for j in range(i+1, n)
                     if max(np.abs(blk(self.X, i, j)).max(), np.abs(blk(Sm, i, j)).max()) > tol]
        self.und = [tuple(sorted(e)) for e in edges]
        self.de = self.und + [(j, i) for i, j in self.und]
        self.nb = [[] for _ in range(n)]
        for i, j in self.de: self.nb[i].append(j)
        self.Xb = {(i, j): blk(self.X, i, j) for i, j in self.de}; self.Sb = {(i, j): blk(Sm, i, j) for i, j in self.de}
        self.Xd = [blk(self.X, i, i) for i in range(n)]; self.Sd = [blk(Sm, i, i) for i in range(n)]
    # ---- frequency-dependent blocks
    def prep(self, z):
        self.z = z; zz = z[:, None, None]
        self.A = [zz*self.Sd[i][None] - self.Xd[i][None] for i in range(self.n)]
        if self.orth: self.B = {e: np.broadcast_to(-self.Xb[e][None].astype(complex), (len(z),)+self.Xb[e].shape) for e in self.de}
        else: self.B = {e: zz*self.Sb[e][None] - self.Xb[e][None] for e in self.de}
    # ---- starting messages
    def closure(self, kind='sqrt'):
        g = {}
        for (i, j) in self.de:
            A = self.A[i]; d = A.shape[-1]
            if kind == 'free': g[(i, j)] = np.linalg.inv(A); continue
            ks = [k for k in self.nb[i] if k != j]
            if not ks: g[(i, j)] = np.linalg.inv(A); continue
            W = sum(self.B[(i, k)] @ self.B[(k, i)] for k in ks)
            g[(i, j)] = sqrt_closure(A, W, self.delta, self.orth)
        return g
    def sweep(self, g, damp=0.0):
        P = {(k, i): self.B[(i, k)] @ g[(k, i)] @ self.B[(k, i)] for (k, i) in self.de}
        gn = {}
        for i in range(self.n):
            for j in self.nb[i]:      # explicit sum over k != j (tot - P_j cancels catastrophically near poles)
                x = self.A[i]
                for k in self.nb[i]:
                    if k != j: x = x - P[(k, i)]
                x = np.linalg.inv(x)
                gn[(i, j)] = x if damp == 0 else (1-damp)*x + damp*g[(i, j)]
        return gn
    def messages(self, T=None, closure='sqrt', maxit=3000, tol=1e-12, damp=0.0):
        g = self.closure(closure); self.resid = None
        if T is not None:
            for _ in range(T): g = self.sweep(g)
            return g
        for it in range(maxit):
            gn = self.sweep(g, damp)
            r = max(np.abs(gn[e]-g[e]).max() for e in self.de) if self.de else 0.0
            g = gn
            if r < tol: break
        self.resid = r if self.de else 0.0; self.nit = it+1 if self.de else 0
        return g
    def site_D(self, g):
        P = {(k, i): self.B[(i, k)] @ g[(k, i)] @ self.B[(k, i)] for (k, i) in self.de}
        return [self.A[i] - (sum(P[(k, i)] for k in self.nb[i]) if self.nb[i] else 0) for i in range(self.n)], P
    def bethe(self, g, scaled=False):
        """returns (Re, Im) of F_B(z) - N log z  [Im meaningful only near real-positive dets, i.e. large y]"""
        D, P = self.site_D(g); re = 0; im = 0; zz = self.z[:, None, None]
        for i in range(self.n):
            a, b = _sl(0, D[i]/zz); re = re + a; im = im + b
        for (i, j) in self.und:
            a, b = _sl(0, np.eye(len(self.bl[i]))[None] - P[(j, i)] @ g[(i, j)]); re = re - a; im = im - b
        return re, im
    def hol(self, g, cyc):
        """ordered holonomy product for vertex tuple cyc (one orientation)"""
        L = len(cyc); W = None
        for k in range(L):
            a, b = cyc[k], cyc[(k+1) % L]
            m = g[(a, b)] @ (-self.B[(a, b)])
            W = m if W is None else W @ m
        return W
    def loops(self, g, cycles):
        re = 0; im = 0
        for c in cycles:
            if any((c[k], c[(k+1) % len(c)]) not in self.B for k in range(len(c))): continue   # a hopping on the ring is exactly zero: term vanishes
            for cc in (tuple(c), tuple(c[::-1])):
                W = self.hol(g, cc); a, b = _sl(0, np.eye(W.shape[-1])[None] - W); re = re + a; im = im + b
        return re, im
    def zeta(self, g):
        """log det(1 - R), R block non-backtracking operator; edge (i->j) carries the space of i"""
        off = {}; k = 0
        for e in self.de: off[e] = k; k += len(self.bl[e[0]])
        R = np.zeros((len(self.z), k, k), complex)
        for (i, j) in self.de:
            m = g[(i, j)] @ (-self.B[(i, j)])
            for kk in self.nb[j]:
                if kk != i:
                    R[:, off[(i, j)]:off[(i, j)]+m.shape[1], off[(j, kk)]:off[(j, kk)]+m.shape[2]] = m
        return _sl(0, np.eye(k)[None] - R)
    def cycles(self, lmax=None):
        adj = self.nb; out = []
        def dfs(start, path, seen):
            v = path[-1]
            for w in adj[v]:
                if w == start and len(path) > 2 and path[1] < path[-1]: out.append(tuple(path))
                elif w > start and w not in seen and (lmax is None or len(path) < lmax): dfs(start, path+[w], seen | {w})
        for s in range(self.n): dfs(s, [s], {s})
        return out

def sqrt_closure(A, W, delta=1e-10, herm=True):
    """solution of g^-1 = A - W^1/2 g W^1/2 :  g = phi(W^-1/2 A) W^-1/2,  phi(c) = 2/(c + sqrt(c^2-4)) (decaying root)"""
    d = A.shape[-1]
    if herm:
        w, v = np.linalg.eigh(W.real); w = np.maximum(w, 0) + delta
        Wm = (v/np.sqrt(w)[:, None, :]) @ np.swapaxes(v, 1, 2)
    else:
        # branch continuous in y and equal to +i y P^1/2 at large y:  W^1/2 := i sqrt_principal(-W)
        w, v = np.linalg.eig(-W - delta*np.eye(d)[None] + 1e-300j); Wm = (v/(1j*np.sqrt(w))[:, None, :]) @ np.linalg.inv(v)
    C = Wm @ A
    c, U = np.linalg.eig(C); s = np.sqrt(c*c - 4)
    s = np.where((np.conj(c)*s).real < 0, -s, s); phi = 2/(c + s)
    return (U*phi[:, None, :]) @ np.linalg.inv(U) @ Wm

def trabs(H, S, blocks, mu, T=None, closure='sqrt', edges=None, loops=None, cycles=None, ny=200, c=1.0,
          damp=0.0, g_ext=None, out=None, Y=None, nodes_w=None, maxit=3000):
    """BZ estimate of (Tr|x|, Tr x).  loops: None | 'zeta' | 'cycles' (cycles = list or None -> all simple cycles)"""
    cv = Cav(H, S, blocks, mu, edges)
    y, w = nodes(ny, c) if nodes_w is None else nodes_w
    if Y is None: Y = 1e3*max(1.0, np.abs(cv.X).max())
    ya = np.concatenate([y, [Y, 2*Y]]) if not cv.orth else y
    cv.prep(1j*ya)
    g = cv.messages(T, closure, damp=damp, maxit=maxit) if g_ext is None else g_ext
    re, im = cv.bethe(g)
    if loops == 'zeta':
        a, b = cv.zeta(g); re = re + a; im = im + b
    elif loops == 'cycles':
        cyc = cv.cycles() if cycles is None else cycles
        if cyc:
            a, b = cv.loops(g, cyc); re = re + a; im = im + b
    if cv.orth: Linf = 0.0; trx = np.trace(cv.X); f = re
    else:      # Richardson in 1/Y^2 for log det S, Tr S^-1 X, and the a/y^2 tail
        a = (re[-2]-re[-1])*Y*Y*4/3; Linf = re[-1] - a/(4*Y*Y); trx = (4*2*Y*im[-1] - Y*im[-2])/3
        f = np.where(y > Y, a/y**2, re[:-2] - Linf)
    if out is not None: out.update(g=g, cv=cv, f=f, Linf=Linf, resid=cv.resid, nit=getattr(cv, 'nit', None))
    return 2/np.pi*np.sum(w*f), trx

def energy(H, S, blocks, nel, mu=None, **kw):
    if mu is None: mu = exact_E(H, S, nel)[1]
    ta, tx = trabs(H, S, blocks, mu, **kw)
    return tx - ta + mu*nel
