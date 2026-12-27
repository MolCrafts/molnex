"""LNR-dual: Local N-Representability relaxation and its dual
("optimal-partition spectral functional").

Primal (per spin, closed shell factor 2):
    E_LNR = min_P 2 tr(P H) + E_es[q(P)]
            s.t. P symmetric, supported on union of cluster blocks,
                 0 <= P[c,c] <= 1  for every cluster c,   2 tr P = Ne
Dual:
    E_LNR = max_{mu, {H_c}: sum_c embed(H_c) = H - mu I}  mu Ne + 2 sum_c tr (H_c)_-
Any feasible split gives a rigorous lower bound on the exact band energy.
Smoothed:  tr(H_c)_-  ->  phi_tau(H_c) = -tau tr log(1+exp(-H_c/tau)) <= tr(H_c)_-.
"""
import numpy as np
from scipy.optimize import minimize


def phi(Hc, tau):
    """Return (phi_tau(Hc), P_c = f(Hc))."""
    e, V = np.linalg.eigh(Hc)
    if tau <= 0:
        f = (e < 0).astype(float)
        val = np.minimum(e, 0).sum()
    else:
        x = e / tau
        val = -tau * np.logaddexp(0, -x).sum()
        f = 0.5 * (1 - np.tanh(0.5 * x))
    return val, (V * f) @ V.T


class LNR:
    def __init__(self, H, clusters, Ne):
        self.H = np.asarray(H, float)
        self.n = len(H)
        self.cl = [np.asarray(c, int) for c in clusters]
        self.Ne = Ne
        m = np.zeros((self.n, self.n))
        for c in self.cl:
            m[np.ix_(c, c)] += 1
        self.m = m
        assert np.all(m.diagonal() > 0), "every orbital must be covered"
        unc = (m == 0) & (np.abs(self.H) > 1e-12)
        assert not unc.any(), f"H elements not covered by any cluster: {np.argwhere(unc)[:5]}"
        self.minv = np.where(m > 0, 1 / np.maximum(m, 1), 0)
        self.sizes = [len(c) for c in self.cl]
        self.off = np.cumsum([0] + [s * s for s in self.sizes])

    def unpack(self, x):
        Xs = [x[self.off[i]:self.off[i + 1]].reshape(s, s) for i, s in enumerate(self.sizes)]
        Xs = [0.5 * (X + X.T) for X in Xs]
        A = np.zeros((self.n, self.n))
        for c, X in zip(self.cl, Xs):
            A[np.ix_(c, c)] += X
        A *= self.minv
        return [X - A[np.ix_(c, c)] for c, X in zip(self.cl, Xs)]

    def split(self, x, mu, v=None):
        H = self.H - mu * np.eye(self.n)
        if v is not None:
            H = H + np.diag(v)
        Hs = H * self.minv
        L = self.unpack(x)
        return [Hs[np.ix_(c, c)] + l for c, l in zip(self.cl, L)]

    def dual(self, x, mu, tau, v=None, grad=True):
        Hc = self.split(x, mu, v)
        val = mu * self.Ne
        Ps = []
        for h in Hc:
            f, P = phi(h, tau)
            val += 2 * f
            Ps.append(P)
        if not grad:
            return val
        A = np.zeros((self.n, self.n))
        for c, P in zip(self.cl, Ps):
            A[np.ix_(c, c)] += P
        Pbar = A * self.minv            # cluster-averaged (consistent at optimum) density matrix
        g = np.concatenate([(2 * (P - Pbar[np.ix_(c, c)])).ravel() for c, P in zip(self.cl, Ps)])
        gmu = self.Ne - 2 * np.trace(Pbar)
        incons = max(np.abs(P - Pbar[np.ix_(c, c)]).max() for c, P in zip(self.cl, Ps))
        return val, g, gmu, Pbar, incons

    def solve(self, taus=(0.5, 0.2, 0.1, 0.05, 0.02), es=None, x0=None, maxiter=4000, verbose=False):
        """es = dict(gamma=matrix (nat x nat), n0=ref populations, atoms=orbital->atom map, vext=None)
        Energy functional adds 1/2 dn^T gamma dn + vext.n with n_A = 2 sum_{a in A} P_aa.
        Dual: max_v  [ D(H + v_orb) - v.n0 - 1/2 (v-vext)^T gamma^-1 (v-vext) ]."""
        nx = self.off[-1]
        nat = 0
        if es is not None:
            at = np.asarray(es['atoms'])
            nat = at.max() + 1
            gi = np.linalg.inv(es['gamma'])
            vext = es.get('vext')
            vext = np.zeros(nat) if vext is None else np.asarray(vext, float)
            n0 = np.asarray(es['n0'], float)
        z = np.zeros(nx + 1 + nat) if x0 is None else x0.copy()
        if x0 is None:
            z[nx] = np.median(np.linalg.eigvalsh(self.H))

        def fun(z, tau):
            x, mu = z[:nx], z[nx]
            if es is None:
                val, g, gmu, _, _ = self.dual(x, mu, tau)
                return -val, -np.concatenate([g, [gmu]])
            v = z[nx + 1:]
            val, g, gmu, Pbar, _ = self.dual(x, mu, tau, v=v[at])
            nA = 2 * np.bincount(at, weights=Pbar.diagonal(), minlength=nat)
            w = gi @ (v - vext)
            val += -v @ n0 - 0.5 * (v - vext) @ w
            gv = nA - n0 - w
            return -val, -np.concatenate([g, [gmu], gv])

        for tau in taus:
            r = minimize(fun, z, args=(tau,), jac=True, method='L-BFGS-B',
                         options=dict(maxiter=maxiter, maxfun=4 * maxiter, ftol=1e-15, gtol=1e-9, maxcor=30))
            z = r.x
            if verbose:
                print(f"  tau={tau}: D={-r.fun:.6f} nit={r.nit} |g|={np.abs(r.jac).max():.2e}")
        x, mu = z[:nx], z[nx]
        out = dict(z=z, mu=mu, tau=taus[-1], D_tau=-r.fun, nit=r.nit)
        if es is None:
            _, _, _, Pbar, inc = self.dual(x, mu, taus[-1])
            out['D0'] = self.dual(x, mu, 0.0, grad=False)     # rigorous lower bound
        else:
            v = z[nx + 1:]
            _, _, _, Pbar, inc = self.dual(x, mu, taus[-1], v=v[at])
            out['v'] = v
            out['nA'] = 2 * np.bincount(at, weights=Pbar.diagonal(), minlength=nat)
            out['D0'] = (self.dual(x, mu, 0.0, v=v[at], grad=False) - v @ n0
                         - 0.5 * (v - vext) @ gi @ (v - vext))
        out['P'] = Pbar
        out['incons'] = inc
        # primal energy of the averaged P (equals D at exact optimum)
        out['Eprimal'] = 2 * np.sum(Pbar * self.H)
        return out


def exact_band(H, Ne):
    e = np.linalg.eigvalsh(H)
    nocc = Ne // 2
    E = 2 * e[:nocc].sum() + (Ne % 2) * e[nocc]
    return E


def exact_P(H, Ne):
    e, V = np.linalg.eigh(H)
    nocc = Ne // 2
    return V[:, :nocc] @ V[:, :nocc].T


# ---------- cluster builders (atom based) ----------
def atom_orbs(norb):
    off = np.cumsum([0] + list(norb))
    return [np.arange(off[i], off[i + 1]) for i in range(len(norb))]


def clusters_from_atoms(atom_sets, orbs):
    # drop sets contained in others
    sets = [frozenset(s) for s in atom_sets]
    keep = []
    for s in sorted(set(sets), key=lambda s: -len(s)):
        if not any(s < k or s == k for k in keep):
            keep.append(s)
    return [np.concatenate([orbs[a] for a in sorted(s)]) for s in keep], [sorted(s) for s in keep]


def bond_sets(nb):
    return [{i, j} for i in range(len(nb)) for j in nb[i] if i < j]


def star_sets(nb):
    return [{i, *nb[i]} for i in range(len(nb))]


def shell2_sets(nb):
    out = []
    for i in range(len(nb)):
        s = {i, *nb[i]}
        for j in nb[i]:
            s |= set(nb[j])
        out.append(s)
    return out


def bondstar_sets(nb):
    """cluster per bond i-j = star(i) U star(j)"""
    return [{i, j, *nb[i], *nb[j]} for i in range(len(nb)) for j in nb[i] if i < j]
