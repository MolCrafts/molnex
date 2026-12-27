"""Pair objects as a low-rank one-particle density matrix in a small FLOATING function set.
xi = (y, C): y = centres/exponents/directions of the floating functions (nonlinear), C = m x nf coefficients.
E(R) = min_{y,C} E_det.  The linear part C is minimised by a Roothaan solve (only a solver for the inner
minimisation; no Hamiltonian is parametrised), the nonlinear part by BFGS with envelope-theorem gradients.
Objects may be restricted to sub-sets of functions (sparsity mask) -> direct minimisation instead."""
from pobj import *
from pyscf import gto, scf, ao2mo

class FB:
    def __init__(self, funcs):
        self.model = Model(funcs, [{i: 1.0} for i in range(len(funcs))])
        nf = len(funcs)
        # identity-object coefficient params are at the tail of x0; strip them
        self.ny = len(self.model.x0) - (nf if FREEALL else 0)
        self.y0 = self.model.x0[:self.ny].copy(); self.nf = nf
        self.dm = None
    def prims(self, y):
        x = np.concatenate([y, np.ones(self.nf)]) if FREEALL else y
        return self.model.build(x)          # c, a, W (nf x nprim)
    def energy(self, y, Cf, Zs, Rs, field=None):
        c, a, W = self.prims(y)
        return det_energy(c, a, np.dot(Cf, W), Zs, Rs, field)
    def fints(self, y, Zs, Rs, field=None):
        c, a, W = self.prims(onp.asarray(y)); W = onp.asarray(W)
        S, T, V, G, P, p = prim_integrals(onp.asarray(c), onp.asarray(a), Zs, Rs)
        h = T + V
        if field is not None: h = h + onp.einsum('ij,ijx,x->ij', S, P, field)
        Sf = W @ S @ W.T; hf = W @ h @ W.T
        Gf = onp.einsum('pi,qj,rk,sl,ijkl->pqrs', W, W, W, W, G, optimize=True)
        dip = onp.einsum('pi,qj,ij,ijx->pqx', W, W, S, P)
        return Sf, hf, Gf, dip
    def scf(self, y, Zs, Rs, m, field=None, dm0=None):
        Zs = onp.asarray(Zs, float); Rs = onp.asarray(Rs, float)
        Sf, hf, Gf, dip = self.fints(y, Zs, Rs, field)
        en = float(vnn(Zs, Rs))
        if field is not None: en -= float(onp.einsum('a,ax,x->', Zs, Rs, field))
        mol = gto.M(); mol.nelectron = 2 * m; mol.verbose = 0; mol.incore_anyway = True
        mf = scf.RHF(mol); mf.get_hcore = lambda *a: hf; mf.get_ovlp = lambda *a: Sf
        mf._eri = ao2mo.restore(8, Gf, self.nf); mf.energy_nuc = lambda *a: en
        mf.conv_tol = 1e-12; mf.max_cycle = 200
        mf.kernel(dm0 if dm0 is not None else self.dm)
        if not mf.converged:
            mf = mf.newton(); mf.kernel(mf.make_rdm1())
        self.dm = mf.make_rdm1(); self.mf = mf; self.dip = dip; self.Sf = Sf
        return mf.e_tot, mf.mo_coeff[:, :m].T.copy()
    def dipole(self, Zs, Rs):
        return onp.einsum('a,ax->x', onp.asarray(Zs, float), onp.asarray(Rs, float)) - onp.einsum('pq,pqx->x', self.dm, self.dip)

def opt_fb(fb, Zs, m, geom=None, q0=None, Rs=None, y0=None, field=None, gtol=2e-6, maxiter=500, freeze=None):
    """minimise over y (and nuclear internal coordinates q if geom given). freeze: boolean mask over y held fixed."""
    Zs = onp.asarray(Zs, float); nq = 0 if geom is None else len(q0)
    y0 = fb.y0 if y0 is None else y0
    z0 = onp.concatenate([q0, y0]) if nq else y0.copy()
    cache = {}
    def fg(z):
        R = onp.asarray(geom(z[:nq])) if nq else onp.asarray(Rs, float)
        e, Cf = fb.scf(z[nq:], Zs, R, m, field)
        g = grad(lambda zz: fb.energy(zz[nq:], Cf, Zs, geom(zz[:nq]) if nq else R, field))(z)
        g = onp.array(g)
        if freeze is not None: g[nq:][freeze] = 0
        cache['C'] = Cf
        return e, g
    z = z0
    for rep in range(3):
        r = minimize(fg, z, jac=True, method='BFGS', options=dict(gtol=gtol, maxiter=maxiter)); z = r.x
        if onp.abs(r.jac).max() < 2e-5: break
    e, Cf = fb.scf(z[nq:], Zs, onp.asarray(geom(z[:nq])) if nq else onp.asarray(Rs, float), m, field)
    return e, z[:nq], z[nq:], Cf, onp.abs(r.jac).max()

def heavy_funcs(Z, R0=(0, 0, 0.), ncore=3, nval=1, floatp=True, tag=None):
    """core (ncore s primitives, uncontracted, pinned together), nval valence s and p shells at one floating centre each"""
    R0 = list(onp.asarray(R0, float)); f = []
    ce = {1: [0.27], 2: [0.27, 0.05], 3: [0.9, 0.17, 0.045]}[ncore]
    f.append({'t': 'S', 'c': R0, 'a': ce[0] * Z * Z})
    for e in ce[1:]: f.append({'t': 'S', 'at': 0, 'a': e * Z * Z})
    av = [0.009 * Z * Z] if nval == 1 else [0.005 * Z * Z, 0.02 * Z * Z]
    for a in av:
        i = len(f); f.append({'t': 'S', 'c': [R0[0], R0[1], R0[2] + 0.01], 'a': a})
        j = len(f); f.append({'t': 'P', 'c': R0, 'a': a, 'u': [1., 0, 0]})
        f.append({'t': 'P', 'at': j, 'aeq': j, 'u': [0, 1., 0]}); f.append({'t': 'P', 'at': j, 'aeq': j, 'u': [0, 0, 1.]})
    return f
