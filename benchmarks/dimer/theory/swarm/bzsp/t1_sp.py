"""toy sp TB: relative energies along scans. exact vs BZ at fixed point and T=0..3 (sqrt closure and free start)"""
import numpy as np
from bzlib import *
from models import *
def scan(title, geoms, labels, ring=False, nel=None, c=8.0, ny=160, **bk):
    print('\n== %s ==' % title)
    rows = {}
    for lab, (sp, xyz, bonds) in zip(labels, geoms):
        H, bl = build(sp, xyz, bonds, **bk); ne = nelec(sp) if nel is None else nel
        Ee, mu, w = exact_E(H, None, ne)
        kw = dict(c=c, ny=ny)
        if ring: kw.update(loops='cycles')
        o = {}
        r = {'exact': Ee, 'fixed pt': energy(H, None, bl, ne, mu, out=o, **kw)}
        if ring: r['fp, no ring'] = energy(H, None, bl, ne, mu, c=c, ny=ny)
        for T in range(4): r['sqrt T=%d' % T] = energy(H, None, bl, ne, mu, T=T, **kw)
        for T in range(4): r['free T=%d' % T] = energy(H, None, bl, ne, mu, T=T, closure='free', **kw)
        r['_nit'] = o['nit']; r['_gap'] = w[ne//2]-w[ne//2-1]
        for k, v in r.items(): rows.setdefault(k, []).append(v)
    print('  geometry        ' + ' '.join('%9s' % l for l in labels) + '   | abs err at first, max |err| of dE')
    ex = np.array(rows['exact'])
    for k, v in rows.items():
        v = np.array(v)
        if k.startswith('_'): print('  %-14s  ' % k[1:] + ' '.join('%9.3f' % x for x in v)); continue
        d = v - v[0]
        print('  %-14s  ' % k + ' '.join('%9.4f' % x for x in d) + '   | %+9.4f  %8.4f' % (v[0]-ex[0], np.abs(d-(ex-ex[0])).max()))
    return rows
print('energies = 2*sum(eps_occ) in eV; dE relative to first geometry; mu = exact mid-gap at each geometry')
scan('ethylene twist (12 e); per-spin reference 0.1535/0.5962/1.2707', [ethylene(p) for p in (0, 30, 60, 90)], ['0', '30', '60', '90'])
scan('butadiene central torsion (22 e), 180 = s-trans', [butadiene(t) for t in (180, 150, 120, 90, 60, 0)], ['180', '150', '120', '90', '60', '0'])
scan('methane D2d squash (8 e), HCH angle', [xh_n(tet(t)) for t in (109.47, 80, 95, 120, 140)], ['109.47', '80', '95', '120', '140'])
scan('water-like XH2 (8 e; es=-29, ep=-14), HXH angle', [xh_n([[np.sin(np.radians(t/2)), 0, np.cos(np.radians(t/2))], [-np.sin(np.radians(t/2)), 0, np.cos(np.radians(t/2))]]) for t in (100, 80, 90, 120, 150, 180)],
     ['100', '80', '90', '120', '150', '180'], nel=8, es=-29.0, ep=-14.0)
scan('propene methyl rotation (18 e)', [propene(t) for t in (0, 20, 40, 60)], ['0', '20', '40', '60'])
scan('propene C=C twist (18 e)', [propene_twist(t) for t in (0, 30, 60, 90)], ['0', '30', '60', '90'])
scan('octatetraene C8H10 torsion about central C4-C5 single bond (42 e)', [polyene(8, {3: t}) for t in (180, 150, 120, 90, 0)], ['180', '150', '120', '90', '0'])
scan('octatetraene C8H10 twist about C3=C4 double bond (42 e)', [polyene(8, {2: t}) for t in (180, 150, 120, 90)], ['180', '150', '120', '90'])
scan('dodecahexaene C12H14 torsion about central single bond C6-C7... (k=5 is double; use k=5 twist) (62 e)', [polyene(12, {5: t}) for t in (180, 150, 120)], ['180', '150', '120'])
b = 2.0
scan('benzene-like C6H6 (30 e), hop*exp(-2(r-r0)): D6h 1.40 | Kekule +-0.04 | +-0.08 | chair pucker 0.15 | 0.30 A', [ring_cnhn(6, [1.40]*6), ring_cnhn(6, [1.36, 1.44]*3), ring_cnhn(6, [1.32, 1.48]*3), ring_cnhn(6, [1.40]*6, pucker=0.15), ring_cnhn(6, [1.40]*6, pucker=0.30)],
     ['D6h', 'K.04', 'K.08', 'puck.15', 'puck.30'], ring=True, beta=b)
scan('cyclobutadiene-like C4H4 (20 e): square 1.45 | rect 1.40/1.50 | 1.35/1.55 | pucker 0.2', [ring_cnhn(4, [1.45]*4), ring_cnhn(4, [1.40, 1.50]*2), ring_cnhn(4, [1.35, 1.55]*2), ring_cnhn(4, [1.45]*4, pucker=0.2)],
     ['square', 'r.05', 'r.10', 'puck.2'], ring=True, beta=b)
