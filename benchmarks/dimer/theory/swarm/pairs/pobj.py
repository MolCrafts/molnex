"""Shaped floating pair objects.  Closed-shell single determinant of m non-orthogonal pair orbitals, each a
short contraction of floating s-Gaussian lobes (p functions = antisymmetric lobe pairs).
E(R) = min_xi [F(xi) + sum_A -Z_A phi_xi(R_A)] + V_nn ; nuclei enter only through bare Coulomb.
All of T, Pauli (S^-1, exchange) and Coulomb are derived; autograd supplies exact gradients."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_vendor'))
import autograd.numpy as np
from autograd import grad, value_and_grad
from autograd.scipy.special import erf
import numpy as onp
from scipy.optimize import minimize

A2B = 1.8897259886; KCAL = 627.5095
FREEALL = True   # all contraction coefficients free (row scale is a harmless gauge)
HLOBE = 0.10   # lobe half-separation in units of a^-1/2

def F0(x):
    big = x > 1e-3
    xs = np.where(big, x, 1.0)
    f_big = 0.5 * np.sqrt(np.pi / xs) * erf(np.sqrt(xs))
    xm = np.where(big, 0.0, x)
    f_small = 1 - xm / 3 + xm ** 2 / 10 - xm ** 3 / 42 + xm ** 4 / 216
    return np.where(big, f_big, f_small)

def prim_integrals(c, a, Zs, Rs, eri=True):
    n = a.shape[0]
    p = a[:, None] + a[None, :]
    mu = a[:, None] * a[None, :] / p
    d2 = np.sum((c[:, None] - c[None]) ** 2, -1)
    S = (2 * np.sqrt(a[:, None] * a[None, :]) / p) ** 1.5 * np.exp(-mu * d2)
    T = S * mu * (3 - 2 * mu * d2)
    P = (a[:, None, None] * c[:, None] + a[None, :, None] * c[None]) / p[..., None]
    V = 0.
    for A in range(len(Zs)):
        V = V - Zs[A] * S * 2 * np.sqrt(p / np.pi) * F0(p * np.sum((P - Rs[A]) ** 2, -1))
    if not eri: return S, T, V, None, P, p
    pf = np.reshape(p, (-1,)); Pf = np.reshape(P, (-1, 3)); Sf = np.reshape(S, (-1,))
    rho = pf[:, None] * pf[None, :] / (pf[:, None] + pf[None, :])
    D2 = np.sum((Pf[:, None] - Pf[None]) ** 2, -1)
    G = Sf[:, None] * Sf[None, :] * 2 * np.sqrt(rho / np.pi) * F0(rho * D2)
    return S, T, V, np.reshape(G, (n, n, n, n)), P, p

def vnn(Zs, Rs):
    e = 0.
    for i in range(len(Zs)):
        for j in range(i):
            e = e + Zs[i] * Zs[j] / np.sqrt(np.sum((Rs[i] - Rs[j]) ** 2))
    return e

def det_energy(c, a, C, Zs, Rs, field=None, parts=False):
    S, T, V, G, P, p = prim_integrals(c, a, Zs, Rs)
    So = np.dot(np.dot(C, S), C.T)
    D = 2 * np.dot(C.T, np.dot(np.linalg.inv(So), C))
    eT = np.sum(D * T); eV = np.sum(D * V)
    J = 0.5 * np.einsum('ijkl,ij,kl->', G, D, D)
    K = -0.25 * np.einsum('ilkj,ij,kl->', G, D, D)
    E = eT + eV + J + K + vnn(Zs, Rs)
    if field is not None:
        mu = np.einsum('a,ax->x', Zs, Rs) - np.einsum('ij,ijx->x', D * S, P)
        E = E - np.dot(mu, field)
    if parts: return dict(E=E, T=eT, V=eV, J=J, K=K, Vnn=vnn(Zs, Rs), D=D, S=S, P=P, p=p)
    return E

class Model:
    """funcs: list of dicts
         {'t':'S','c':[3],'a':float}                      one s lobe
         {'t':'P','c':[3],'a':float,'u':[3]}              p function as lobe pair along u
         optional 'at': j  -> share the centre of function j ; 'aeq': j -> share the exponent of function j
         optional 'fixc': True -> centre is not a parameter (kept at given value)
       objs: list of dicts {func_index: coefficient}; the first entry of each object is held at its value."""
    def __init__(self, funcs, objs):
        self.funcs = funcs; self.objs = objs
        x = []; self.sl = []
        for f in funcs:
            d = {}
            if 'at' not in f and not f.get('fixc'): d['c'] = (len(x), len(x) + 3); x += list(f['c'])
            if 'aeq' not in f: d['a'] = len(x); x.append(onp.log(f['a']))
            if f['t'] == 'P': d['u'] = (len(x), len(x) + 3); x += list(f['u'])
            self.sl.append(d)
        self.csl = []
        for o in objs:
            ks = list(o.keys()); row = []
            for q, k in enumerate(ks):
                if q == 0 and not FREEALL: row.append((k, None, o[k]))
                else: row.append((k, len(x), None)); x.append(o[k])
            self.csl.append(row)
        self.x0 = onp.array(x, float)
        # primitive bookkeeping
        self.pstart = []; n = 0
        for f in funcs: self.pstart.append(n); n += 1 if f['t'] == 'S' else 2
        self.nprim = n

    def _centre(self, x, j):
        f = self.funcs[j]
        if 'at' in f: return self._centre(x, f['at'])
        if f.get('fixc'): return np.array(f['c'], dtype=float)
        s = self.sl[j]['c']; return x[s[0]:s[1]]
    def _expo(self, x, j):
        f = self.funcs[j]
        if 'aeq' in f: return self._expo(x, f['aeq'])
        return np.exp(x[self.sl[j]['a']])

    def build(self, x):
        cs = []; as_ = []; w = []   # per-primitive centre, exponent, weight inside its function
        for j, f in enumerate(self.funcs):
            c = self._centre(x, j); a = self._expo(x, j)
            if f['t'] == 'S':
                cs.append(c); as_.append(a); w.append(1.0)
            else:
                s = self.sl[j]['u']; u = x[s[0]:s[1]]
                uh = u / np.sqrt(np.sum(u ** 2) + 1e-24)
                d = HLOBE / np.sqrt(a) * uh
                cs += [c + d, c - d]; as_ += [a, a]; w += [1 / (4 * HLOBE), -1 / (4 * HLOBE)]
        c = np.stack(cs); a = np.stack(as_)
        rows = []
        for row in self.csl:
            r = [0.0] * self.nprim
            for (k, ix, val) in row:
                coef = val if ix is None else x[ix]
                st = self.pstart[k]
                if self.funcs[k]['t'] == 'S': r[st] = r[st] + coef * w[st]
                else:
                    r[st] = r[st] + coef * w[st]; r[st + 1] = r[st + 1] + coef * w[st + 1]
            rows.append(np.stack([ri if not isinstance(ri, float) else np.array(ri) for ri in r]))
        C = np.stack(rows)
        return c, a, C

    def energy(self, x, Zs, Rs, field=None):
        c, a, C = self.build(x)
        return det_energy(c, a, C, Zs, Rs, field)

def optimise(model, Zs, Rs, x0=None, field=None, gtol=1e-6, maxiter=3000, method='BFGS'):
    Zs = onp.asarray(Zs, float); Rs = onp.asarray(Rs, float)
    f = value_and_grad(lambda x: model.energy(x, Zs, Rs, field))
    def fg(x):
        v, g = f(x); return float(v), onp.array(g)
    x = model.x0 if x0 is None else x0
    for rep in range(4):
        r = minimize(fg, x, jac=True, method=method, options=dict(gtol=gtol, maxiter=maxiter)); x = r.x
        if onp.abs(r.jac).max() < 3e-5: break
    return r.fun, r.x, r

def optimise_joint(model, Zs, geom, q0, x0=None, gtol=1e-6, maxiter=4000):
    """geom(q) -> Rs (autograd-compatible); joint minimisation over nuclear internal coords q and objects x."""
    Zs = onp.asarray(Zs, float); nq = len(q0)
    f = value_and_grad(lambda y: model.energy(y[nq:], Zs, geom(y[:nq])))
    def fg(y):
        v, g = f(y); return float(v), onp.array(g)
    y = onp.concatenate([q0, model.x0 if x0 is None else x0])
    for rep in range(4):
        r = minimize(fg, y, jac=True, method='BFGS', options=dict(gtol=gtol, maxiter=maxiter)); y = r.x
        if onp.abs(r.jac).max() < 3e-5: break
    return r.fun, r.x[:nq], r.x[nq:], r

def rhf(Zs, Rs, basis='6-31g*', field=None, ret=False):
    from pyscf import gto, scf
    sym = {1: 'H', 6: 'C', 7: 'N', 8: 'O'}
    mol = gto.M(atom=[(sym[int(z)], tuple(r)) for z, r in zip(Zs, onp.asarray(Rs))], unit='Bohr', basis=basis, verbose=0)
    mf = scf.RHF(mol)
    if field is not None:
        mol.set_common_orig([0, 0, 0])
        h = mol.intor('int1e_kin') + mol.intor('int1e_nuc') + onp.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *a: h
    mf.conv_tol = 1e-11; mf.kernel()
    e = mf.e_tot
    if field is not None: e -= onp.dot(field, onp.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords()))
    return (e, mf, mol) if ret else e
