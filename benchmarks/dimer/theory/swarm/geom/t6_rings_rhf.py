import numpy as np, sys
from lib import *
ring = lambda n: [(i, (i+1) % n) for i in range(n)]
naph = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(4,6),(6,7),(7,8),(8,9),(9,5)]
print('== Hueckel, mu=0: adding whole rings as fragments (ring-LM) ==')
for name, n, ed, rings in (('benzene', 6, ring(6), [list(range(6))]), ('naphthalene', 10, naph, [[0,1,2,3,4,5],[4,5,6,7,8,9]]),
                           ('styrene', 8, ring(6)+[(0,6),(6,7)], [list(range(6))])):
    H = huckel(n, ed); bl = [[i] for i in range(n)]
    fr = dedupe([list(f) for f in bond_frags(bl, ed)] + rings)
    print('  %-12s exact %.4f  LM-1 %.4f  LM-2(bond frags) %.4f  ring-LM %.4f' % (name, exact_gc(H, 0.), l1_solve(H, bl, 0.)[0], frag_gc(H, bond_frags(bl, ed), 0.)[0], frag_gc(H, fr, 0.)[0]))
print('== RHF/STO-3G Fock matrices in Loewdin basis (dense, all-electron): 2*sum(eps_occ) ==')
from pyscf import gto, scf
from spmodel import ethylene
from geomlib import united
def fock(species, xyz):
    mol = gto.M(atom=[(s, tuple(x)) for s, x in zip(species, xyz)], basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(); S = mf.get_ovlp(); F = mf.get_fock()
    w, v = np.linalg.eigh(S); X = (v/np.sqrt(w)) @ v.T
    sl = mol.aoslice_by_atom(); bl = [list(range(a[2], a[3])) for a in sl]
    return X @ F @ X, bl, mol.nelectron
print('  ethylene twist (HCH 120): phi, exact, dE exact, dE LM atom-blocks, dE LM united-blocks, abs err atom, united [eV]')
ev = 27.2114; res = []
for phi in (0, 30, 60, 90):
    sp, xyz, bonds = ethylene(phi); F, bl, ne = fock(sp, xyz); ub = united(sp, bonds, bl)
    res.append((phi, exact_N(F, ne)*ev, l1_N(F, bl, ne)[0]*ev, l1_N(F, ub, ne)[0]*ev))
for r in res: print('   %3d %10.3f %7.3f %7.3f %7.3f   %8.3f %8.3f' % (r[0], r[1], r[1]-res[0][1], r[2]-res[0][2], r[3]-res[0][3], r[2]-r[1], r[3]-r[1]))
print('  water bend (r=0.96): angle, dE exact, dE LM atom-blocks, abs err   [eV]'); res = []
for th in (90, 100, 105, 110, 120, 140, 180):
    t = np.radians(th/2); xyz = [np.zeros(3), 0.96*np.array([np.sin(t), 0, np.cos(t)]), 0.96*np.array([-np.sin(t), 0, np.cos(t)])]
    F, bl, ne = fock(['O', 'H', 'H'], xyz); res.append((th, exact_N(F, ne)*ev, l1_N(F, bl, ne)[0]*ev))
for r in res: print('   %3d %8.3f %8.3f  %8.3f' % (r[0], r[1]-res[2][1], r[2]-res[2][2], r[2]-r[1]))
