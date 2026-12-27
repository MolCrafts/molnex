"""Non-orthogonal formulation: M(z) = zS - (F - mu S) directly in the AO basis (no Loewdin).
usage: t3_nonorth.py <basis> mols... | t3_nonorth.py pauli"""
import numpy as np, sys, pickle, time
from bzlib import *
from t2_real import trunc, pairs13, triangles, EV
def truncS(S, bl, pairs):
    return trunc(S, bl, pairs)
def pert_no(F, S, F0, S0, mu, nel, bl, ny=120, c=1.0):
    """bonded (F0,S0) reference solved exactly + first/second order in (zdS - dX); constants from the same expansion at large y"""
    N = len(F); y, w = nodes(ny, c); Y = 1e3*max(1.0, np.abs(F-mu*S).max()); ya = np.concatenate([y, [Y, 2*Y]]); z = 1j*ya
    X0 = F0 - mu*S0; dX = (F - mu*S) - X0; dS = S - S0
    M0 = z[:, None, None]*S0[None] - X0[None]; dM = z[:, None, None]*dS[None] - dX[None]
    G0 = np.linalg.inv(M0); GV = G0 @ dM
    sg, ld = np.linalg.slogdet(M0/z[:, None, None]); f0 = ld + 1j*np.angle(sg)
    t1 = np.trace(GV, axis1=1, axis2=2); t2 = -0.5*np.einsum('qij,qji->q', GV, GV)
    out = {}
    for k, F_ in (('PT0', f0), ('PT1', f0+t1), ('PT2', f0+t1+t2)):
        re, im = F_.real, F_.imag
        a = (re[-2]-re[-1])*Y*Y*4/3; Linf = re[-1]-a/(4*Y*Y); trx = (8*Y*im[-1]-Y*im[-2])/3
        f = np.where(y > Y, a/y**2, re[:-2]-Linf); out[k] = trx - 2/np.pi*np.sum(w*f) + mu*nel
    return out
def analyse(d, ny=120, c=1.0, maxit=300):
    F, S, bl, nel = d['F'], d['S'], d['bl'], d['nel']; n = len(bl); bonds = [tuple(sorted(b)) for b in d['bonds']]
    Ee, mu, wv = exact_E(F, S, nel); r = {'exact': Ee}
    allp = [(i, j) for i in range(n) for j in range(i+1, n)]; p13 = pairs13(n, bonds)
    FB, SB = trunc(F, bl, bonds), trunc(S, bl, bonds); F13, S13 = trunc(F, bl, p13), trunc(S, bl, p13)
    r['_min eig S bonded-only'] = np.linalg.eigvalsh(SB)[0]
    def ge(F_, S_):
        try: return exact_E(F_, S_, nel)[0]
        except Exception: return np.nan       # truncated S not positive definite
    r['_min eig S bonded+1-3'] = np.linalg.eigvalsh(S13)[0]
    r['gen. diag bonded-only (F,S)'] = ge(FB, SB); r['gen. diag bonded+1-3'] = ge(F13, S13)
    r['S -> 1 (F only, AO)'] = exact_E(F, None, nel)[0]
    kw = dict(c=c, ny=ny, maxit=maxit); cyc = Cav(F, S, bl, mu, edges=bonds).cycles()
    r['BZ(zS-H) bonded fp'] = energy(F, S, bl, nel, mu, edges=bonds, loops='cycles', cycles=cyc, **kw)
    for T in (0, 1, 2): r['BZ(zS-H) bonded T=%d' % T] = energy(F, S, bl, nel, mu, edges=bonds, loops='cycles', cycles=cyc, T=T, **kw)
    o = {}
    r['BZ(zS-H) loopy all fp'] = energy(F, S, bl, nel, mu, damp=0.3, out=o, **kw); r['_resid loopy'] = o['resid']
    r['BZ(zS-H) loopy all+tri fp'] = energy(F, S, bl, nel, mu, g_ext=o['g'], loops='cycles', cycles=triangles(n, allp), **kw)
    for T in (1, 2): r['BZ(zS-H) loopy all+tri T=%d' % T] = energy(F, S, bl, nel, mu, T=T, loops='cycles', cycles=triangles(n, allp), **kw)
    if sum(len(b) for b in bl)*(n-1) <= 400: r['BZ(zS-H) loopy all+zeta fp'] = energy(F, S, bl, nel, mu, g_ext=o['g'], loops='zeta', **kw)
    for k, v in pert_no(F, S, FB, SB, mu, nel, bl, ny, c).items(): r['bonded + '+k] = v
    for k, v in pert_no(F13, S13, FB, SB, mu, nel, bl, ny, c).items():
        if k == 'PT2': r['bonded + PT2, 1-3 only'] = v
    return r
def table(rows, labs, unit=EV):
    print('  %-30s' % 'method' + ' '.join('%9s' % l for l in labs[1:]) + '   | abs err(first)   max|err dE|')
    ex = np.array([r['exact'] for r in rows])
    for k in rows[0]:
        v = np.array([r.get(k, np.nan) for r in rows])
        if k.startswith('_'): print('  %-30s' % k[1:] + ' '.join('%9.2e' % x for x in v)); continue
        dd = (v-v[0])*unit; de = (ex-ex[0])*unit
        print('  %-30s' % k + ' '.join('%9.4f' % x for x in dd[1:]) + '   | %+10.4f %10.4f' % ((v[0]-ex[0])*unit, np.abs(dd-de).max()))
def pauli():
    print('closed-shell (Pauli) repulsion from the orbital-energy sum, AO basis with overlap; energies in meV rel. to r = 8 A (first geometry)')
    print('3-body = dE(He3, r) - 3 dE(He2, r) (equilateral) or - 2 dE(He2,r) - dE(He2,2r) (linear), each with its own SCF Fock matrix')
    for basis in ('sto-3g', '6-31gs'):
        res = {}
        for m in ('he2', 'he3', 'he3lin', 'ne2'):
            data = pickle.load(open('cache/%s_%s.pkl' % (m, basis), 'rb')); rows = []
            for d in data:
                F, S, bl, nel = d['F'], d['S'], d['bl'], d['nel']; n = len(bl)
                Ee, mu, wv = exact_E(F, S, nel); allp = [(i, j) for i in range(n) for j in range(i+1, n)]; tri = triangles(n, allp)
                kw = dict(c=1.0, ny=120, edges=allp)
                r = {'exact': Ee, 'S -> 1 (F only)': exact_E(F, None, nel)[0],
                     'Loewdin, 1st order in S': 2*(np.trace(F) - np.sum(0.5*(F @ (S-np.eye(len(S))) + (S-np.eye(len(S))) @ F).diagonal())) if nel == 2*len(F) else np.nan,
                     'BZ(zS-H) fp, tree part only': energy(F, S, bl, nel, mu, **kw)}
                if tri: r['BZ(zS-H) fp + triangle'] = energy(F, S, bl, nel, mu, loops='cycles', cycles=tri, **kw)
                for T in (0, 1, 2): r['BZ(zS-H) T=%d%s' % (T, ' + triangle' if tri else '')] = energy(F, S, bl, nel, mu, T=T, loops='cycles', cycles=tri, **kw)
                for T in (0, 1): r['BZ(zS-H) free start T=%d%s' % (T, ' + triangle' if tri else '')] = energy(F, S, bl, nel, mu, T=T, closure='free', loops='cycles', cycles=tri, **kw)
                if n == 3: r['BZ(zS-H) nearest pairs only fp'] = energy(F, S, bl, nel, mu, **dict(kw, edges=[(0, 1), (1, 2)]))
                rows.append(r)
            res[m] = (rows, data)
            print('\n== %s  RHF/%s  (%d AO, %d e), r = %s ==' % (m, basis, len(data[0]['S']), data[0]['nel'], [d['lab'] for d in data]))
            table(rows, [str(d['lab']) for d in data], unit=EV*1000)
        # three-body, equilateral: needs he2 at the same r
        print('\n  3-body part (meV), equilateral He3, RHF/%s:   r   exact   tree-only   +triangle   T=0+tri   T=1+tri' % basis)
        r2, _ = res['he2']; r3, d3 = res['he3']
        for i in range(1, len(d3)):
            tb = lambda k3, k2: ((r3[i][k3]-r3[0][k3]) - 3*(r2[i][k2]-r2[0][k2]))*EV*1000
            print('     %s  %9.3f %9.3f %9.3f %9.3f %9.3f' % (d3[i]['lab'], tb('exact', 'exact'), tb('BZ(zS-H) fp, tree part only', 'BZ(zS-H) fp, tree part only'), tb('BZ(zS-H) fp + triangle', 'BZ(zS-H) fp, tree part only'),
                  tb('BZ(zS-H) T=0 + triangle', 'BZ(zS-H) T=0'), tb('BZ(zS-H) T=1 + triangle', 'BZ(zS-H) T=1')))
if __name__ == '__main__':
    if sys.argv[1] == 'pauli': pauli(); sys.exit()
    basis = sys.argv[1]
    for m in sys.argv[2:]:
        t0 = time.time(); data = pickle.load(open('cache/%s_%s.pkl' % (m, basis.replace('*', 's')), 'rb'))
        rows = [analyse(d) for d in data]
        print('\n== %s  RHF/%s  AO basis with overlap (non-orthogonal form), dE in eV rel. to first geometry (%.0fs) ==' % (m, basis, time.time()-t0))
        table(rows, [str(d['lab']) for d in data]); sys.stdout.flush()
