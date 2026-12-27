"""smoothness of E_T along scans (fixed mu) and force errors: frozen messages vs differentiated through. toy sp TB, eV"""
import numpy as np, sys
PART = sys.argv[1]
from bzlib import *
from models import *
KW = dict(c=8.0, ny=120)
def egc(H, mu, nel):
    w = np.linalg.eigvalsh(H) - mu; return np.sum(w - np.abs(w)) + mu*nel
def E(H, bl, nel, mu, T, cyc=None, g_ext=None, out=None):
    return energy(H, None, bl, nel, mu, T=T, loops='cycles' if cyc else None, cycles=cyc, g_ext=g_ext, out=out, **KW)
def fd_stats(x, e):
    d1 = np.gradient(e, x); d2 = np.diff(e, 2)/(x[1]-x[0])**2; d3 = np.diff(e, 3)/(x[1]-x[0])**3
    return np.abs(d2).max(), np.abs(d3).max()
if PART != 'B': print('== A. smoothness: fine scans at fixed mu; a kink shows as d3 ~ d2/h, a jump as d1 ~ dE/h ==')
def scan(title, xs, make, nel, mu, ring=False, Ts=(0, 1, 2, None), part='A1'):
    if PART != part: return
    print('\n%s   (%d points, h = %.4g)' % (title, len(xs), xs[1]-xs[0]))
    ex = []; res = {T: [] for T in Ts}
    for x in xs:
        H, bl = make(x); ex.append(egc(H, mu, nel))
        for T in Ts: res[T].append(E(H, bl, nel, mu, T, RING if ring else None))
    ex = np.array(ex); h = xs[1]-xs[0]; D = lambda v, k: np.abs(np.diff(v, k)).max()/h**k
    print('   exact E range %.4f; finite differences of exact: max|d1| %.4g  max|d2| %.4g  max|d3| %.4g' % (ex.max()-ex.min(), D(ex, 1), D(ex, 2), D(ex, 3)))
    print('   level   max|E_T-E_ex|   finite differences of E_T: max|d2|, max|d3|    of (E_T-E_ex): max|d1|, max|d2|, max|d3|')
    for T in Ts:
        v = np.array(res[T]); d = v-ex
        print('   %-6s %12.6f   %12.4g %12.4g      %12.4g %12.4g %12.4g' % ('T=%s' % ('fp' if T is None else T), np.abs(d).max(), D(v, 2), D(v, 3), D(d, 1), D(d, 2), D(d, 3)))
    if PART == 'A2':
        print('   lambda, E_exact, E_T - E_exact for T = %s:' % (Ts,))
        for i in list(range(0, len(xs), 5)): print('    %.2f %12.5f ' % (xs[i], ex[i]) + ' '.join('%+10.5f' % (res[T][i]-ex[i]) for T in Ts))
    return ex, res
mk = lambda p: build(*ethylene(p))
scan('ethylene twist -20..20 deg through the planar symmetric geometry, mu = -9', np.linspace(-20, 20, 41), mk, 12, -9.0)
scan('ethylene twist 70..110 deg through the perpendicular geometry (exact HOMO/LUMO crossing: exact itself has a kink), mu = -9', np.linspace(70, 110, 41), mk, 12, -9.0)
scan('ethylene twist 40..60 deg (generic)', np.linspace(40, 60, 41), mk, 12, -9.0)
def ch4_stretch(r):
    sp, xyz, b = xh_n(tet(109.47)); xyz = [np.array(x) for x in xyz]; xyz[1] = xyz[1]/np.linalg.norm(xyz[1])*r
    return build(sp, xyz, b, beta=2.0, cut=(1.5, 2.5))
scan('CH4: one C-H stretched 1.0..3.0 A; hop*exp(-2(r-r0))*switch(1.5 r0..2.5 r0), hopping exactly 0 beyond 2.725 A; mu = -11', np.linspace(1.0, 3.0, 81), ch4_stretch, 8, -11.0)
def c2h4_stretch(r):
    sp, xyz, b = ethylene(0.0, rcc=r); return build(sp, xyz, b, beta=2.0, cut=(1.5, 2.5))
scan('C2H4: C=C stretched 1.2..3.8 A, same switch (0 beyond 3.5 A); mu = -9', np.linspace(1.2, 3.8, 105), c2h4_stretch, 12, -9.0)
sp6, xyz6, b6 = ring_cnhn(6, [1.40]*6); RING = [tuple(range(6))]
def benz_open(lam):
    H, bl = build(sp6, xyz6, b6, beta=2.0); f = float(switch(np.array(lam), 0.0, 1.0)); i, j = bl[0], bl[1]
    H[np.ix_(i, j)] *= f; H[np.ix_(j, i)] *= f; return H, bl
scan('benzene ring opening: hopping of one C-C bond scaled by C-inf switch(lambda), lambda 0..1.2 (zero for lambda >= 1); ring term on; mu = -9', np.linspace(0, 1.2, 61), benz_open, 30, -9.0, ring=True, Ts=(0, 1, 2, 3, None), part='A2')
sp4, xyz4, b4 = ring_cnhn(4, [1.40, 1.50]*2); RING = [tuple(range(4))]
def c4_open(lam):
    H, bl = build(sp4, xyz4, b4, beta=2.0); f = float(switch(np.array(lam), 0.0, 1.0)); i, j = bl[0], bl[1]
    H[np.ix_(i, j)] *= f; H[np.ix_(j, i)] *= f; return H, bl
scan('rectangular C4H4 ring opening (one short bond switched off); ring term on; mu = exact mid-gap at lambda=0 (-9)', np.linspace(0, 1.2, 61), c4_open, 20, -9.0, ring=True, Ts=(0, 1, 2, 3, None), part='A2')

if PART == 'B': print('\n== B. forces dE/dq: exact | total derivative of E_T (finite difference of the T-level energy) | frozen messages (only explicit H dependence) ==')
if PART == 'B': print('   err_total = dE_T/dq - exact;  err_frozen = frozen - exact;  (frozen - total) is the non-stationarity of the functional at level T')
def forces(title, make, q, h, nel, mu, ring=None, Ts=(0, 1, 2, 3, None), unit=''):
    if PART != 'B': return
    Hp, bl = make(q+h); Hm, _ = make(q-h); H0, _ = make(q)
    fex = (egc(Hp, mu, nel)-egc(Hm, mu, nel))/(2*h)
    print('\n%s: exact dE/dq = %.5f %s' % (title, fex, unit))
    for T in Ts:
        ft = (E(Hp, bl, nel, mu, T, ring)-E(Hm, bl, nel, mu, T, ring))/(2*h)
        o = {}; E(H0, bl, nel, mu, T, ring, out=o); g = o['g']
        ff = (E(Hp, bl, nel, mu, T, ring, g_ext=g)-E(Hm, bl, nel, mu, T, ring, g_ext=g))/(2*h)
        print('   T=%-3s total %10.5f (err %+9.5f, %6.2f%%)   frozen %10.5f (err %+9.5f, %6.2f%%)' % ('fp' if T is None else T, ft, ft-fex, 100*(ft-fex)/abs(fex), ff, ff-fex, 100*(ff-fex)/abs(fex)))
forces('ethylene twist at 30 deg', mk, 30.0, 0.05, 12, -9.0, unit='eV/deg')
forces('ethylene twist at 60 deg', mk, 60.0, 0.05, 12, -9.0, unit='eV/deg')
forces('CH4 C-H stretch at 1.15 A', ch4_stretch, 1.15, 1e-3, 8, -11.0, unit='eV/A')
mb = lambda t: build(*butadiene(t)); muB = exact_E(mb(120.0)[0], None, 22)[1]
forces('butadiene central torsion at 120 deg', mb, 120.0, 0.05, 22, muB, unit='eV/deg')
mo = lambda t: build(*polyene(8, {3: t})); muO = exact_E(mo(140.0)[0], None, 42)[1]
forces('octatetraene central single-bond torsion at 140 deg', mo, 140.0, 0.05, 42, muO, unit='eV/deg')
mo2 = lambda r: build(*polyene(8, r1=r), beta=2.0); muO2 = exact_E(mo2(1.34)[0], None, 42)[1]
forces('octatetraene: all double bonds stretched together, at 1.34 A', mo2, 1.34, 1e-3, 42, muO2, unit='eV/A')
mz = lambda d: build(*ring_cnhn(6, [1.40-d, 1.40+d]*3), beta=2.0)
forces('benzene Kekule coordinate d at 0.03 A (ring term on)', mz, 0.03, 1e-3, 30, -9.0, ring=[tuple(range(6))], unit='eV/A')
mp = lambda p: build(*ring_cnhn(6, [1.40]*6, pucker=p), beta=2.0)
forces('benzene chair pucker at 0.10 A (ring term on)', mp, 0.10, 1e-3, 30, -9.0, ring=[tuple(range(6))], unit='eV/A')
mc = lambda d: build(*ring_cnhn(4, [1.45-d, 1.45+d]*2), beta=2.0)
forces('C4H4 rectangular distortion d at 0.05 A (ring term on)', mc, 0.05, 1e-3, 20, -9.0, ring=[tuple(range(4))], unit='eV/A')
