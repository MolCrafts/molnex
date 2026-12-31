"""RHF Fock and overlap matrices (AO basis) for the scans; cached in cache/<mol>_<basis>.npz"""
import numpy as np, sys, os, pickle
from pyscf import gto, scf
from models import ethylene, xh_n, tet, butadiene, ring_cnhn, place
def water(t, r=0.96):
    a = np.radians(t/2); return ['O', 'H', 'H'], [np.zeros(3), r*np.array([np.sin(a), 0, np.cos(a)]), r*np.array([-np.sin(a), 0, np.cos(a)])]
def nh3(beta, r=1.012):
    b = np.radians(beta); return ['N']+['H']*3, [np.zeros(3)]+[r*np.array([np.sin(b)*np.cos(2*np.pi*k/3), np.sin(b)*np.sin(2*np.pi*k/3), -np.cos(b)]) for k in range(3)]
def ch4(t):
    sp, xyz, _ = xh_n(tet(t)); return sp, xyz
def c2h4(p):
    sp, xyz, _ = ethylene(p, hch=117.0); return sp, xyz
def c2h6(tau, rcc=1.53, rch=1.09, a=111.2):
    c1 = np.zeros(3); c2 = np.array([rcc, 0, 0.]); d = np.array([0, 1., 0])
    h1 = [place(d+c1, c1, c2, rch, a, 120.0*k+tau) for k in range(3)]   # H on c2
    h0 = [place(d+c2, c2, c1, rch, a, 120.0*k) for k in range(3)]       # H on c1
    return ['C', 'C']+['H']*6, [c1, c2]+h0+h1
def ch3oh(tau):
    c = np.zeros(3); o = np.array([1.43, 0, 0.]); d = np.array([0, 1., 0.])
    ho = place(d+c, c, o, 0.96, 108.5, 0.0)
    hc = [place(ho, o, c, 1.09, 110.0, tau+120.0*k) for k in range(3)]
    return ['C', 'O', 'H', 'H', 'H', 'H'], [c, o, ho]+hc
def h2co(wag, rco=1.21, rch=1.11, hch=116.5):
    a = np.radians(hch/2); w = np.radians(wag); c = np.zeros(3); o = np.array([0, 0, rco])
    hs = [rch*np.array([s*np.sin(a), np.cos(a)*np.sin(w), -np.cos(a)*np.cos(w)]) for s in (1, -1)]
    return ['C', 'O', 'H', 'H'], [c, o]+hs
def benz(kind):
    sp, xyz, _ = {'D6h': ring_cnhn(6, [1.40]*6, rch=1.08), 'K.04': ring_cnhn(6, [1.36, 1.44]*3, rch=1.08), 'puck.15': ring_cnhn(6, [1.40]*6, rch=1.08, pucker=0.15)}[kind]
    return sp, xyz
def buta(t):
    sp, xyz, _ = butadiene(t); return sp, xyz
def he2(r): return ['He', 'He'], [np.zeros(3), np.array([r, 0, 0.])]
def he3(r): return ['He']*3, [np.zeros(3), np.array([r, 0, 0.]), np.array([r/2, r*np.sqrt(3)/2, 0.])]
def he3lin(r): return ['He']*3, [np.zeros(3), np.array([r, 0, 0.]), np.array([2*r, 0, 0.])]
def ne2(r): return ['Ne', 'Ne'], [np.zeros(3), np.array([r, 0, 0.])]
SCANS = {'h2o': (water, [104.5, 90, 120, 150, 180]), 'nh3': (nh3, [68.2, 75, 82, 90]), 'ch4': (ch4, [109.47, 95, 125]),
         'c2h4': (c2h4, [0, 30, 60, 90]), 'c2h6': (c2h6, [60, 30, 0]), 'ch3oh': (ch3oh, [60, 30, 0]), 'h2co': (h2co, [0, 20, 40]),
         'c4h6': (buta, [180, 120, 90]), 'benzene': (benz, ['D6h', 'K.04', 'puck.15']),
         'he2': (he2, [8.0, 3.0, 2.5, 2.0, 1.5]), 'he3': (he3, [8.0, 3.0, 2.5, 2.0, 1.5]), 'he3lin': (he3lin, [8.0, 3.0, 2.5, 2.0, 1.5]), 'ne2': (ne2, [8.0, 3.0, 2.5, 2.0])}
def bonds_of(sp, xyz):
    xyz = np.asarray(xyz); out = []
    for i in range(len(sp)):
        for j in range(i+1, len(sp)):
            r = np.linalg.norm(xyz[i]-xyz[j]); nh = (sp[i] == 'H') + (sp[j] == 'H')
            if sp[i] == 'He' or sp[i] == 'Ne': continue
            if (nh == 1 and r < 1.3) or (nh == 0 and r < 1.75): out.append((i, j))
    return out
def run(name, basis):
    f, labs = SCANS[name]; out = []
    for lab in labs:
        sp, xyz = f(lab)
        mol = gto.M(atom=[(s, tuple(x)) for s, x in zip(sp, xyz)], basis=basis, verbose=0)
        mf = scf.RHF(mol); mf.conv_tol = 1e-10; mf.max_cycle = 200; mf.kernel()
        if not mf.converged:
            mf = scf.newton(mf); mf.kernel()
        S = mf.get_ovlp(); F = mf.get_fock()
        bl = [list(range(a[2], a[3])) for a in mol.aoslice_by_atom()]
        out.append(dict(lab=lab, sp=sp, xyz=np.array(xyz), F=F, S=S, bl=bl, nel=mol.nelectron, bonds=bonds_of(sp, xyz), etot=mf.e_tot, conv=mf.converged, eorb=mf.mo_energy))
        print(name, basis, lab, 'E=%.6f' % mf.e_tot, 'conv', mf.converged, 'nao', len(S), flush=True)
    pickle.dump(out, open('cache/%s_%s.pkl' % (name, basis.replace('*', 's')), 'wb'))
if __name__ == '__main__':
    names = sys.argv[2:] or list(SCANS)
    for n in names: run(n, sys.argv[1])
