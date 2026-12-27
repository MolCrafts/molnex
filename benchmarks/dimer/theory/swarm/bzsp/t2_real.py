"""Real RHF Fock matrices, Loewdin-orthogonalised: what survives of 2*sum(eps_occ) and its geometry dependence.
usage: t2_real.py <basis> [mols...]"""
import numpy as np, sys, pickle, itertools, time
from bzlib import *
EV = 27.2114
def lowdin(F, S):
    w, v = np.linalg.eigh(S); X = (v/np.sqrt(w)) @ v.T; return X @ F @ X
def trunc(F, bl, pairs):
    G = np.zeros_like(F)
    for b in bl: G[np.ix_(b, b)] = F[np.ix_(b, b)]
    for i, j in pairs:
        G[np.ix_(bl[i], bl[j])] = F[np.ix_(bl[i], bl[j])]; G[np.ix_(bl[j], bl[i])] = F[np.ix_(bl[j], bl[i])]
    return G
def pairs13(n, bonds):
    nb = [set() for _ in range(n)]
    for i, j in bonds: nb[i].add(j); nb[j].add(i)
    out = set(tuple(sorted(b)) for b in bonds)
    for j in range(n):
        for a, b in itertools.combinations(sorted(nb[j]), 2): out.add((a, b))
    return sorted(out)
def triangles(n, pairs):
    ps = set(pairs); return [t for t in itertools.combinations(range(n), 3) if (t[0], t[1]) in ps and (t[1], t[2]) in ps and (t[0], t[2]) in ps]
def united(sp, bonds, bl):
    par = {}
    for i, j in bonds:
        if sp[i] == 'H' and sp[j] != 'H': par[i] = j
        if sp[j] == 'H' and sp[i] != 'H': par[j] = i
    heavy = [i for i, s in enumerate(sp) if s != 'H']; ub = []
    for h in heavy:
        b = list(bl[h])
        for k, p in par.items():
            if p == h: b += list(bl[k])
        ub.append(b)
    hb = [(heavy.index(i), heavy.index(j)) for i, j in bonds if sp[i] != 'H' and sp[j] != 'H']
    return ub, hb
def pert(F, F0, mu, nel, y, w, bl, vpairs):
    """bonded reference solved exactly (dense inverse = cavity fixed point + path products), rest by PT / pair determinants"""
    N = len(F); z = 1j*y; I = np.eye(N)
    M0 = z[:, None, None]*I[None] - (F0 - mu*I)[None]; G0 = np.linalg.inv(M0); dM = -(F - F0)
    f0 = np.linalg.slogdet(M0/z[:, None, None])[1]
    GV = G0 @ dM[None]
    t1 = np.trace(GV, axis1=1, axis2=2).real; t2 = -0.5*np.einsum('qij,qji->q', GV, GV).real
    pd = 0; t2d = 0
    for i, j in vpairs:
        ix = list(bl[i])+list(bl[j]); V = np.zeros((len(ix),)*2); di = len(bl[i])
        V[:di, di:] = dM[np.ix_(bl[i], bl[j])]; V[di:, :di] = dM[np.ix_(bl[j], bl[i])]
        gv = G0[:, ix][:, :, ix] @ V[None]
        pd = pd + np.linalg.slogdet(np.eye(len(ix))[None] + gv)[1]
        t2d = t2d + np.trace(gv, axis1=1, axis2=2).real - 0.5*np.einsum('qij,qji->q', gv, gv).real
    base = np.trace(F) - mu*N + mu*nel; q = lambda f: base - 2/np.pi*np.sum(w*f)
    return dict(PT1=q(f0+t1), PT2=q(f0+t1+t2), PT2pair=q(f0+t2d), pairdet=q(f0+pd))
def analyse(d, ny=120, c=1.0, maxit=300, full=True):
    FL = lowdin(d['F'], d['S']); bl = d['bl']; nel = d['nel']; n = len(bl); bonds = [tuple(sorted(b)) for b in d['bonds']]
    Ee, mu, wv = exact_E(FL, None, nel); r = {'exact': Ee}
    allp = [(i, j) for i in range(n) for j in range(i+1, n)]; p13 = pairs13(n, bonds)
    y, w = nodes(ny, c); z = 1j*y
    # quadrature check
    M = z[:, None, None]*np.eye(len(FL))[None] - (FL - mu*np.eye(len(FL)))[None]
    r['quad check'] = np.trace(FL) - mu*len(FL) + mu*nel - 2/np.pi*np.sum(w*np.linalg.slogdet(M/z[:, None, None])[1])
    FB = trunc(FL, bl, bonds); F13 = trunc(FL, bl, p13)
    r['(a) diag bonded-only'] = exact_E(FB, None, nel)[0]; r['(a) diag bonded+1-3'] = exact_E(F13, None, nel)[0]
    kw = dict(c=c, ny=ny, maxit=maxit)
    cyc = Cav(FL, None, bl, mu, edges=bonds).cycles()
    o = {}
    r['(a) BZ bonded graph fp'] = energy(FL, None, bl, nel, mu, edges=bonds, loops='cycles', cycles=cyc, out=o, **kw)
    for T in (0, 1, 2): r['(a) BZ bonded T=%d' % T] = energy(FL, None, bl, nel, mu, edges=bonds, loops='cycles', cycles=cyc, T=T, **kw)
    tri = triangles(n, allp); tri13 = triangles(n, p13)
    for T in (0, 1, 2, 3):
        r['(b) loopy all T=%d' % T] = energy(FL, None, bl, nel, mu, T=T, **kw)
        r['(b) loopy all+tri T=%d' % T] = energy(FL, None, bl, nel, mu, T=T, loops='cycles', cycles=tri, **kw)
    o = {}
    r['(b) loopy all fp'] = energy(FL, None, bl, nel, mu, damp=0.3, out=o, **kw); r['_resid loopy'] = o['resid']
    g = o['g']
    r['(b) loopy all+tri fp'] = energy(FL, None, bl, nel, mu, g_ext=g, loops='cycles', cycles=tri, **kw)
    if sum(len(b) for b in bl)*(n-1) <= 400: r['(b) loopy all+zeta fp'] = energy(FL, None, bl, nel, mu, g_ext=g, loops='zeta', **kw)
    o = {}
    r['(b) loopy 1-3 fp'] = energy(FL, None, bl, nel, mu, edges=p13, damp=0.3, out=o, **kw)
    r['(b) loopy 1-3+tri fp'] = energy(FL, None, bl, nel, mu, edges=p13, g_ext=o['g'], loops='cycles', cycles=tri13, **kw)
    nb = [p for p in allp if p not in set(bonds)]
    for k, v in pert(FL, FB, mu, nel, y, w, bl, nb).items(): r['(c) bonded + '+k] = v
    nb13 = [p for p in p13 if p not in set(bonds)]
    for k, v in pert(F13, FB, mu, nel, y, w, bl, nb13).items():
        if k in ('PT2', 'pairdet'): r['(c) bonded + %s, 1-3 only' % k] = v
    ub, hb = united(d['sp'], bonds, bl)
    if len(ub) >= 3:
        nu = len(ub); allu = [(i, j) for i in range(nu) for j in range(i+1, nu)]
        FU = trunc(FL, ub, hb); r['(d) united: diag bonded-only'] = exact_E(FU, None, nel)[0]
        cu = Cav(FL, None, ub, mu, edges=hb).cycles()
        r['(d) united: BZ bonded fp'] = energy(FL, None, ub, nel, mu, edges=hb, loops='cycles', cycles=cu, **kw)
        for T in (0, 1, 2): r['(d) united: BZ bonded T=%d' % T] = energy(FL, None, ub, nel, mu, edges=hb, loops='cycles', cycles=cu, T=T, **kw)
        o = {}
        r['(d) united: loopy all fp'] = energy(FL, None, ub, nel, mu, damp=0.3, out=o, **kw); r['_resid united'] = o['resid']
        r['(d) united: loopy all+tri fp'] = energy(FL, None, ub, nel, mu, g_ext=o['g'], loops='cycles', cycles=triangles(nu, allu), **kw)
        nbu = [p for p in allu if p not in set(hb)]
        for k, v in pert(FL, FU, mu, nel, y, w, ub, nbu).items(): r['(d) united: bonded + '+k] = v
    # size of couplings
    nrm = lambda ps: np.sqrt(sum(2*np.sum(FL[np.ix_(bl[i], bl[j])]**2) for i, j in ps))
    r['_|F| bonded'] = nrm(bonds); r['_|F| 1-3'] = nrm(nb13); r['_|F| beyond'] = nrm([p for p in allp if p not in set(p13)])
    r['_gap'] = wv[nel//2]-wv[nel//2-1]
    return r
if __name__ == '__main__':
    basis = sys.argv[1]; mols = sys.argv[2:]
    for m in mols:
        t0 = time.time(); data = pickle.load(open('cache/%s_%s.pkl' % (m, basis.replace('*', 's')), 'rb'))
        rows = [analyse(d) for d in data]; labs = [str(d['lab']) for d in data]
        print('\n== %s  RHF/%s  Loewdin basis, %d orbitals, %d e;  2*sum(eps_occ), dE in eV rel. to first geometry  (%.0fs) ==' % (m, basis, len(data[0]['S']), data[0]['nel'], time.time()-t0))
        print('  %-34s' % 'method' + ' '.join('%9s' % l for l in labs[1:]) + '   | abs err(first) eV   max|err dE|')
        ex = np.array([r['exact'] for r in rows])
        for k in rows[0]:
            v = np.array([r.get(k, np.nan) for r in rows])
            if k.startswith('_'): print('  %-34s' % k[1:] + ' '.join('%9.2e' % x for x in v)); continue
            dd = (v-v[0])*EV; de = (ex-ex[0])*EV
            print('  %-34s' % k + ' '.join('%9.4f' % x for x in dd[1:]) + '   | %+10.4f %10.4f' % ((v[0]-ex[0])*EV, np.abs(dd-de).max()))
        sys.stdout.flush()
