import numpy as np, sys
from fsgo import *
from scipy.optimize import minimize
from pyscf import gto, scf
A2B = 1.8897259886
HART2KCAL = 627.5095

def rhf(Zs, Rs, basis='6-31g*'):
    sym = {1: 'H', 6: 'C', 7: 'N', 8: 'O'}
    mol = gto.M(atom=[(sym[int(z)], r) for z, r in zip(Zs, Rs)], unit='Bohr', basis=basis, verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-10).e_tot

def guess(Zs, Rs, bonds, lone):
    """core on each heavy atom; one pair per bond (toward H or midpoint); lone = dict atom -> list of direction vectors"""
    c, a = [], []
    for Z, R in zip(Zs, Rs):
        if Z > 2: c.append(R.copy()); a.append(0.27 * Z ** 2)
    for i, j in bonds:
        f = 0.62 if (Zs[i] > 1 and Zs[j] == 1) else 0.5
        c.append(Rs[i] + f * (Rs[j] - Rs[i])); a.append(0.36)
    for i, dirs in lone.items():
        for d in dirs:
            d = np.asarray(d, float); c.append(Rs[i] + 0.25 * d / np.linalg.norm(d)); a.append(0.55)
    return np.array(c), np.array(a)

def water(theta, r=0.9572 * A2B):
    t = np.radians(theta) / 2
    return np.array([8., 1, 1]), np.array([[0, 0, 0], [0, r * np.sin(t), r * np.cos(t)], [0, -r * np.sin(t), r * np.cos(t)]])

def relax_all(Zs, Rs0, c0, a0, internal=None):
    """joint optimisation of nuclei and pairs"""
    n = len(a0); N = len(Zs)
    def f(x):
        Rs = x[:3 * N].reshape(N, 3); c, a = unpack(x[3 * N:], n)
        return energy(c, a, Zs, Rs)
    r = minimize(lambda x: f(x).real, np.concatenate([Rs0.ravel(), pack(c0, a0)]), jac=lambda x: csgrad(f, x), method='BFGS', options=dict(gtol=1e-7, maxiter=4000))
    Rs = r.x[:3 * N].reshape(N, 3); c, a = unpack(r.x[3 * N:], n)
    return r.fun, Rs, c, a

def ang(a, b, c): 
    u, v = a - b, c - b
    return np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))

if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'h2o':
        Zs, Rs = water(104.5)
        c0, a0 = guess(Zs, Rs, [(0, 1), (0, 2)], {0: [[1, 0, -1], [-1, 0, -1]]})
        E, R, c, a = relax_all(Zs, Rs, c0, a0)
        print('H2O FSGO full opt: E', E, 'r_OH (A)', np.linalg.norm(R[1] - R[0]) / A2B, 'angle', ang(R[1], R[0], R[2]))
        print(' pairs: dist from O', np.linalg.norm(c - R[0], axis=1), 'exps', a)
        print(' ref RHF/6-31G*: r=0.947 A, angle 105.5; exp 0.957, 104.5')
        # Hellmann-Feynman check at a non-stationary nuclear geometry: relax electrons only, compare
        Zs, Rs = water(95.0, 1.9)
        E0, c, a = optimise(c, a, Zs, Rs)
        Fes = es_force(c, a, Zs, Rs)
        Fnum = np.zeros_like(Fes); h = 2e-3
        for A in range(3):
            for x in range(3):
                Rp = Rs.copy(); Rp[A, x] += h; Ep, _, _ = optimise(c, a, Zs, Rp)
                Rm = Rs.copy(); Rm[A, x] -= h; Em, _, _ = optimise(c, a, Zs, Rm)
                Fnum[A, x] = -(Ep - Em) / (2 * h)
        print(' HF theorem check (electrons re-relaxed at each displaced geometry):')
        print('  electrostatic force\n', Fes, '\n  -dE/dR numerical\n', Fnum, '\n  max abs diff', np.abs(Fes - Fnum).max())
        # bend curve, electrons relaxed, r fixed
        print(' bend scan (r=0.9572 A): theta  E_FSGO-min  E_RHF-min (kcal/mol)')
        th = [80, 85, 90, 95, 100, 105, 110, 115, 120]; ef = []; er = []
        for t in th:
            Zs, Rs = water(t); e, c, a = optimise(c, a, Zs, Rs); ef.append(e); er.append(rhf(Zs, Rs))
        ef = np.array(ef); er = np.array(er)
        for t, x, y in zip(th, (ef - ef.min()) * HART2KCAL, (er - er.min()) * HART2KCAL): print(f'   {t:4d} {x:8.2f} {y:8.2f}')
    if what == 'nh3':
        r = 1.012 * A2B; t = np.radians(106.7)
        # C3v geometry
        cb = np.sqrt((1 + 2 * np.cos(t)) / 3); sb = np.sqrt(1 - cb ** 2)
        Rs = np.array([[0, 0, 0]] + [[r * sb * np.cos(p), r * sb * np.sin(p), -r * cb] for p in (0, 2 * np.pi / 3, 4 * np.pi / 3)])
        Zs = np.array([7., 1, 1, 1])
        c0, a0 = guess(Zs, Rs, [(0, 1), (0, 2), (0, 3)], {0: [[0, 0, 1]]})
        E, R, c, a = relax_all(Zs, Rs, c0, a0)
        print('NH3 FSGO: E', E, 'r_NH', np.linalg.norm(R[1] - R[0]) / A2B, 'HNH', ang(R[1], R[0], R[2]), ' ref RHF/6-31G*: 1.002 A, 107.2')
        # planar constrained -> inversion barrier
        Rp = np.array([[0, 0, 0]] + [[r * np.cos(p), r * np.sin(p), 0] for p in (0, 2 * np.pi / 3, 4 * np.pi / 3)])
        def fpl(x):
            rr = x[0]; Rq = Rp / r * rr; cc, aa = unpack(x[1:], 5); return energy(cc, aa, Zs, Rq)
        c0, a0 = guess(Zs, Rp, [(0, 1), (0, 2), (0, 3)], {0: [[0, 0, 1]]}); c0[-1] = [0, 0, 0.3]
        x0 = np.concatenate([[r], pack(c0, a0)])
        rp = minimize(lambda x: fpl(x).real, x0, jac=lambda x: csgrad(fpl, x), method='BFGS', options=dict(gtol=1e-7))
        print('   planar: lone pair position', unpack(rp.x[1:], 5)[0][-1], 'r_NH', rp.x[0] / A2B)
        print('   planar E', rp.fun, 'inversion barrier kcal/mol', (rp.fun - E) * HART2KCAL, ' (RHF/6-31G* ~6.5, exp 5.8)')
    if what == 'ch4':
        d = 1.087 * A2B / np.sqrt(3)
        Rs = np.array([[0, 0, 0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]]); Zs = np.array([6., 1, 1, 1, 1])
        c0, a0 = guess(Zs, Rs, [(0, i) for i in range(1, 5)], {})
        E, R, c, a = relax_all(Zs, Rs, c0, a0)
        print('CH4 FSGO: E', E, 'r_CH', [np.linalg.norm(R[i] - R[0]) / A2B for i in range(1, 5)], 'HCH', ang(R[1], R[0], R[2]), 'ref RHF/6-31G* 1.084 A, E=-40.195')
        # saturation: CH4 + H (closed-shell not possible) -> CH4 + H2 approach? use H2 + H2 instead below
        # umbrella/angle stiffness: move one H by bending 10 deg
    if what == 'sat':
        # saturation test: He...H2 analog: H2 + H2 (rectangular approach) vs RHF; two pairs
        print('H2 + H2 parallel approach (D2h), r_HH=1.4: d   E_int FSGO   E_int RHF/6-31G* (kcal/mol)')
        Zs = np.ones(4)
        def geom(d): return np.array([[0, 0, -0.7], [0, 0, 0.7], [d, 0, -0.7], [d, 0, 0.7]])
        Rs = geom(30.); c0 = np.array([[0, 0, 0], [30., 0, 0]]); e0, c, a = optimise(c0, [0.33, 0.33], Zs, Rs); r0 = rhf(Zs, Rs)
        for d in [6, 5, 4, 3.5, 3, 2.5, 2.0]:
            Rs = geom(d); e, c, a = optimise(np.array([[0, 0, 0], [d, 0, 0]]), [0.33, 0.33], Zs, Rs)
            print(f'  {d:4.1f} {(e - e0) * HART2KCAL:9.3f} {(rhf(Zs, Rs) - r0) * HART2KCAL:9.3f}')
    if what in ('c2h6', 'c2h4'):
        def ethane(phi, rcc=1.531 * A2B, rch=1.096 * A2B, hcc=np.radians(111.2)):
            Rs = [[0, 0, -rcc / 2], [0, 0, rcc / 2]]
            for k in range(3):
                p = 2 * np.pi * k / 3; Rs.append([rch * np.sin(hcc) * np.cos(p), rch * np.sin(hcc) * np.sin(p), -rcc / 2 + rch * np.cos(hcc)])
            for k in range(3):
                p = 2 * np.pi * k / 3 + np.radians(phi); Rs.append([rch * np.sin(hcc) * np.cos(p), rch * np.sin(hcc) * np.sin(p), rcc / 2 - rch * np.cos(hcc)])
            return np.array([6., 6, 1, 1, 1, 1, 1, 1]), np.array(Rs)
        def ethene(phi, rcc=1.339 * A2B, rch=1.087 * A2B, hcc=np.radians(121.3)):
            Rs = [[0, 0, -rcc / 2], [0, 0, rcc / 2]]
            for s in (1, -1): Rs.append([s * rch * np.sin(hcc), 0, -rcc / 2 + rch * np.cos(hcc)])
            p = np.radians(phi)
            for s in (1, -1): Rs.append([s * rch * np.sin(hcc) * np.cos(p), s * rch * np.sin(hcc) * np.sin(p), rcc / 2 - rch * np.cos(hcc)])
            return np.array([6., 6, 1, 1, 1, 1]), np.array(Rs)
        if what == 'c2h6':
            print('C2H6 rigid torsion: phi  FSGO  RHF/6-31G*  (kcal/mol rel. to staggered=60)')
            res = {}
            for phi in [60, 45, 30, 15, 0]:
                Zs, Rs = ethane(phi)
                c0, a0 = guess(Zs, Rs, [(0, 1)] + [(0, i) for i in (2, 3, 4)] + [(1, i) for i in (5, 6, 7)], {})
                e, c, a = optimise(c0, a0, Zs, Rs); res[phi] = (e, rhf(Zs, Rs))
            for phi in res: print(f'  {phi:3d} {(res[phi][0] - res[60][0]) * HART2KCAL:8.3f} {(res[phi][1] - res[60][1]) * HART2KCAL:8.3f}')
            print('  E_FSGO(staggered)', res[60][0], 'E_RHF', res[60][1])
        else:
            print('C2H4 rigid twist: phi  FSGO  RHF/6-31G* closed shell (kcal/mol rel. planar)')
            res = {}
            for phi in [0, 15, 30, 45, 60, 75, 90]:
                Zs, Rs = ethene(phi)
                best = None
                for bdir in ([0, 1, 0], [np.cos(np.radians(phi / 2 + 90)), np.sin(np.radians(phi / 2 + 90)), 0]):
                    c0, a0 = guess(Zs, Rs, [(0, 2), (0, 3), (1, 4), (1, 5)], {})
                    b = 0.6 * np.array(bdir)
                    c0 = np.vstack([c0, b, -b]); a0 = np.concatenate([a0, [0.3, 0.3]])
                    e, c, a = optimise(c0, a0, Zs, Rs)
                    if best is None or e < best[0]: best = (e, c, a)
                res[phi] = (best[0], rhf(Zs, Rs))
                print(f'  {phi:3d} {(res[phi][0] - res[0][0]) * HART2KCAL:8.2f} {(res[phi][1] - res[0][1]) * HART2KCAL:8.2f}   banana pairs at', np.round(best[1][-2:], 3).tolist(), flush=True)
