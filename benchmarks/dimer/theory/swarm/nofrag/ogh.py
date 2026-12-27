"""Gated-hop (GH) charge/response functional on Slater clouds. numpy, atomic units.

Generalised coordinates y = (n_1..n_N, mu_1x..mu_Nz): electron-population changes of the valence clouds and
Slater dipoles.  Response variables x:
  p_e >= 0   directed transfers i->j  (n_i -= p, n_j += p),  cost  Delta_e p - 2 t_e sqrt(p (2 - p))
  f_e        signed flows on (i,j) with quadratic cost f^2 / (2 c_e)   (linearised GH = bond capacity)
  mu_i       induced dipoles with cost |mu|^2 / (2 alpha_i)
Energy  F(x) = sum separable(x) + g.y + 1/2 y K y,   y = M x,   K = Coulomb kernel of the clouds incl. self terms.
Dual    G(s) = sum_e min_x [separable_e + (M^T (g + K s))_e x_e] - 1/2 s K s   <= min F <= F(x) for ANY s, x.
"""
import numpy as np
from kernels import T, V

def coulomb_matrix(X, b, c=None):
    """K over (n, mu). X bohr (N,3); b cloud exponents; c dipole-cloud exponents (None: charges only)."""
    N = len(X); d = X[None] - X[:, None]            # d[i,j] = x_j - x_i
    R = np.linalg.norm(d, axis=-1) + np.eye(N)
    u = d / R[..., None]; off = ~np.eye(N, dtype=bool)
    def pairwise(e1, e2):
        out = np.zeros((4, N, N))
        for a in np.unique(e1):
            for bb in np.unique(e2):
                m = (e1[:, None] == a) & (e2[None] == bb) & off
                if m.any(): out[:, m] = np.array(T(R[m], a, bb))
        return out
    b = np.asarray(b, float)
    J = pairwise(b, b)[0] + np.diag(5 * b / 16)
    if c is None:
        return J
    c = np.asarray(c, float)
    K = np.zeros((4 * N, 4 * N)); K[:N, :N] = J
    t1 = pairwise(c, b)[1]                               # dipole i, charge j
    Cq = t1[:, :, None] * u                              # (i, j, a)
    K[N:, :N] = Cq.transpose(0, 2, 1).reshape(3 * N, N); K[:N, N:] = K[N:, :N].T
    _, t1, t2, _ = pairwise(c, c)
    eye = np.eye(3)
    Tm = -((t1 / R)[:, :, None, None] * eye + (t2 - t1 / R)[:, :, None, None] * u[:, :, :, None] * u[:, :, None, :])
    Tm[~off] = 0
    for i in range(N): Tm[i, i] = c[i] ** 3 / 48 * eye
    K[N:, N:] = Tm.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)
    return K

def static_gradient(X, b, c, Z, N0, src):
    """dE/dy at the frozen reference caused by the static atoms src[i] (list of source atom indices for atom i)."""
    N = len(X); g = np.zeros(N if c is None else 4 * N)
    for i in range(N):
        for j in src[i]:
            d = X[j] - X[i]; R = np.linalg.norm(d)
            g[i] += -Z[j] * V(R, b[i])[0] + N0[j] * T(R, b[i], b[j])[0]
            if c is not None:
                g[N + 3 * i:N + 3 * i + 3] += -(d / R) * (Z[j] * V(R, c[i])[1] - N0[j] * T(R, c[i], b[j])[1])
    return g

class Problem:
    def __init__(self, K, g, M, kind, a1, a2):
        """kind[e]: 0 = gated-hop edge (a1 = Delta, a2 = t), 1 = quadratic (a1 = capacity/polarisability)."""
        self.K, self.g, self.M, self.kind, self.a1, self.a2 = K, g, M, kind, a1, a2
        self.h = kind == 0; self.q = kind == 1

    def x_of(self, w):
        """separable minimiser for edge potentials w = M^T (g + K s); also the minimum values and capacities."""
        x = np.zeros(len(w)); val = np.zeros(len(w)); cap = np.zeros(len(w))
        h, q = self.h, self.q
        D = self.a1[h] + w[h]; t = self.a2[h]; r = np.sqrt(D * D + 4 * t * t)
        x[h] = np.where(D > 0, 4 * t * t / (r * (r + D)), 1 - D / r)   # = 1 - D/r, stable for small t
        val[h] = np.where(D > 0, -4 * t * t / (r + D), D - r)           # = D - r
        cap[h] = 4 * t * t / r**3
        x[q] = -self.a1[q] * w[q]; val[q] = -0.5 * self.a1[q] * w[q] ** 2; cap[q] = self.a1[q]
        return x, val, cap

    def F(self, x):
        y = self.M @ x; h, q = self.h, self.q
        sep = (self.a1[h] * x[h] - 2 * self.a2[h] * np.sqrt(np.clip(x[h] * (2 - x[h]), 0, None))).sum() + (x[q] ** 2 / (2 * self.a1[q])).sum()
        return sep + self.g @ y + 0.5 * y @ self.K @ y

    def G(self, s):
        w = self.M.T @ (self.g + self.K @ s)
        return self.x_of(w)[1].sum() - 0.5 * s @ self.K @ s

    def solve(self, tol=1e-12, itmax=60, s=None):
        """Newton on the stationarity condition s = M x(g + K s). Returns x, y, F, gap."""
        n = self.K.shape[0]; s = np.zeros(n) if s is None else s
        self.trace = []
        for it in range(itmax):
            w = self.M.T @ (self.g + self.K @ s); x, val, cap = self.x_of(w)
            self.trace.append(self.F(x) - (val.sum() - 0.5 * s @ self.K @ s))
            r = s - self.M @ x
            Jm = np.eye(n) + (self.M * cap) @ self.M.T @ self.K
            ds = -np.linalg.solve(Jm, r)
            G0 = val.sum() - 0.5 * s @ self.K @ s; lam = 1.0
            while lam > 1e-4 and self.G(s + lam * ds) < G0 - 1e-14:
                lam *= 0.5
            s = s + lam * ds
            if np.abs(lam * ds).max() < tol: break
        w = self.M.T @ (self.g + self.K @ s); x = self.x_of(w)[0]
        Fv = self.F(x)
        return x, self.M @ x, Fv, Fv - self.G(s)

    def fixed_point(self, steps, mix=1.0):
        """plain pair-cost iteration s <- M x(g + K s); returns list of (F(x_k), G(s_k))."""
        s = np.zeros(self.K.shape[0]); out = []
        for k in range(steps + 1):
            w = self.M.T @ (self.g + self.K @ s); x = self.x_of(w)[0]
            out.append((self.F(x), self.G(s)))
            s = (1 - mix) * s + mix * (self.M @ x)
        return out
