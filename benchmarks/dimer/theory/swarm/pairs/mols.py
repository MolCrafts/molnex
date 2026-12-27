"""Hierarchy of pair objects on AH_n hydrides (H2O, NH3, CH4): which object gives the right angles?"""
from pobj import *
import sys, time

def unit(v): v = onp.asarray(v, float); return v / onp.linalg.norm(v)

def hydride_model(Z, Hs, lones, level, core=1):
    """heavy atom at origin, Hs: list of H positions (numpy), lones: list of unit directions.
    level: 'S'      one sphere per pair (Frost)
           'lSP'    lone pairs s+p (same centre), bond pairs sphere
           'SP'     all valence pairs s+p one-centre objects
           'SPH'    bond = (s+p near heavy atom) + s near H ; lone = s+p
           'SPPH'   as SPH but lone pair has two s (double zeta) + p, bond has s+p + s(H)
           'MB'     shared floating minimal basis {s, 3p on heavy atom; s on each H}; 4 objects with free coefficients
    """
    funcs = []; objs = []
    funcs.append({'t': 'S', 'c': [0, 0, 0.], 'a': 0.27 * Z * Z}); 
    if core == 1: objs.append({0: 1.0})
    elif core == 2:
        funcs.append({'t': 'S', 'at': 0, 'a': 0.05 * Z * Z}); objs.append({0: 1.0, 1: 0.6})
    else:
        funcs[0]['a'] = 0.9 * Z * Z
        funcs.append({'t': 'S', 'at': 0, 'a': 0.17 * Z * Z}); funcs.append({'t': 'S', 'at': 0, 'a': 0.045 * Z * Z}); objs.append({0: 0.3, 1: 1.0, 2: 0.9})
    aval = 0.009 * Z * Z   # rough valence exponent
    if level == 'MB':
        i0 = len(funcs)
        funcs.append({'t': 'S', 'c': [0, 0, 0.01], 'a': aval})
        for u in onp.eye(3): funcs.append({'t': 'P', 'c': [0.0, 0.0, 0.0], 'a': aval, 'u': list(u)})
        ih = len(funcs)
        for H in Hs: funcs.append({'t': 'S', 'c': list(0.95 * H), 'a': 0.4})
        dirs = [unit(H) for H in Hs] + list(lones)
        for q, d in enumerate(dirs):
            o = {i0: 1.0}
            for k in range(3): o[i0 + 1 + k] = 1.2 * d[k]
            for k in range(len(Hs)): o[ih + k] = (0.8 if k == q else 0.05)
            objs.append(o)
        return Model(funcs, objs)
    for H in Hs:
        d = unit(H); i = len(funcs)
        if level in ('S', 'lSP'):
            funcs.append({'t': 'S', 'c': list(0.6 * H), 'a': 0.5}); objs.append({i: 1.0})
        elif level == 'SP':
            funcs.append({'t': 'S', 'c': list(0.5 * H), 'a': 0.5}); funcs.append({'t': 'P', 'at': i, 'a': 0.6, 'u': list(d)})
            objs.append({i: 1.0, i + 1: 0.3})
        else:
            funcs.append({'t': 'S', 'c': list(0.15 * H), 'a': aval}); funcs.append({'t': 'P', 'at': i, 'a': aval, 'u': list(d)})
            funcs.append({'t': 'S', 'c': list(0.9 * H), 'a': 0.4})
            objs.append({i: 1.0, i + 1: 1.0, i + 2: 0.8})
    for d in lones:
        d = onp.asarray(d); i = len(funcs)
        if level == 'S':
            funcs.append({'t': 'S', 'c': list(0.25 * d), 'a': aval}); objs.append({i: 1.0})
        elif level in ('lSP', 'SP', 'SPH'):
            funcs.append({'t': 'S', 'c': list(0.1 * d), 'a': aval}); funcs.append({'t': 'P', 'at': i, 'a': aval, 'u': list(d)})
            objs.append({i: 1.0, i + 1: 1.0})
        elif level == 'SPPH':
            funcs.append({'t': 'S', 'c': list(0.1 * d), 'a': aval}); funcs.append({'t': 'P', 'at': i, 'a': aval, 'u': list(d)})
            funcs.append({'t': 'S', 'at': i, 'a': 3 * aval})
            objs.append({i: 1.0, i + 1: 1.0, i + 2: 0.2})
    return Model(funcs, objs)

def g_h2o(q):
    r, t = q[0], q[1] / 2
    z = 0.0 * r
    return np.stack([np.stack([z, z, z]), np.stack([z, r * np.sin(t), r * np.cos(t)]), np.stack([z, -r * np.sin(t), r * np.cos(t)])])
def g_nh3(q):   # q = r, beta (angle between N-H and the C3 axis -z)
    r, b = q[0], q[1]; z = 0.0 * r
    rows = [np.stack([z, z, z])]
    for p in (0, 2 * onp.pi / 3, 4 * onp.pi / 3):
        rows.append(np.stack([r * np.sin(b) * onp.cos(p), r * np.sin(b) * onp.sin(p), -r * np.cos(b)]))
    return np.stack(rows)
def g_nh3_planar(q): return g_nh3(np.stack([q[0], 0 * q[0] + onp.pi / 2]))
def hnh(beta): return onp.degrees(onp.arccos(1 - 1.5 * onp.sin(beta) ** 2))
TD = onp.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) / onp.sqrt(3)
def g_ch4(q):   # free cartesian for the 4 H (12 numbers)
    return np.concatenate([np.zeros((1, 3)), np.reshape(q, (4, 3))])
def ang(a, b, c):
    u, v = a - b, c - b; return onp.degrees(onp.arccos(u @ v / onp.linalg.norm(u) / onp.linalg.norm(v)))

def scan(mol, level, core):
    """rigid angle scan (bond length fixed at the RHF/6-31G* value), objects relaxed with warm start; then joint optimisation from the scan minimum"""
    t0 = time.time()
    if mol == 'h2o':
        Zs = [8., 1, 1]; r0 = 0.947 * A2B; grid = [105, 110, 115, 120, 100, 95, 90, 85]
        geom = g_h2o; qof = lambda t: onp.array([r0, onp.radians(t)]); lon = lambda Rs: [unit([0.8, 0, -0.6]), unit([-0.8, 0, -0.6])]; Z = 8
        lab = lambda q: onp.degrees(q[1])
    else:
        Zs = [7., 1, 1, 1]; r0 = 1.002 * A2B; grid = [68, 72, 76, 80, 85, 90, 64, 60, 56]   # beta; 90 = planar
        geom = g_nh3; qof = lambda t: onp.array([r0, onp.radians(t)]); lon = lambda Rs: [onp.array([0, 0, 1.])]; Z = 7
        lab = lambda q: hnh(q[1])
    q = qof(grid[0]); Rs = onp.array(geom(q)); m = hydride_model(Z, Rs[1:], lon(Rs), level, core)
    res = {}
    order = sorted(grid)
    for sweep in (order, order[::-1], order):     # sweep up, down, up with warm starts; keep the lower branch
        x = None
        for t in sweep:
            Rs = onp.array(geom(qof(t)))
            cands = [x] if x is not None else [None]
            if t in res: cands.append(res[t][1])
            for x0 in cands:
                e, xx, r = optimise(m, Zs, Rs, x0=x0)
                if t not in res or e < res[t][0] - 1e-9: res[t] = (e, xx, onp.abs(r.jac).max())
            x = res[t][1]
    ts = sorted(res); es = onp.array([res[t][0] for t in ts]); k = int(es.argmin())
    print(f'{mol} {level} core{core} nprim {m.nprim} scan:', ' '.join(f'{t}:{(e-es.min())*KCAL:.2f}' for t, e in zip(ts, es)), f' Emin {es.min():.5f} max|g| {max(res[t][2] for t in ts):.1e}', flush=True)
    E, q, x, r = optimise_joint(m, Zs, geom, qof(ts[k]), x0=res[ts[k]][1])
    extra = ''
    if mol == 'nh3':
        Ep, qp, xp, rp = optimise_joint(m, Zs, g_nh3_planar, q[:1], x0=res[90][1])
        extra = f' inversion barrier {(Ep-E)*KCAL:.2f} kcal/mol (rigid-scan barrier {(res[90][0]-es.min())*KCAL:.2f})'
    print(f'{mol} {level} core{core} nprim {m.nprim} npar {len(x)} JOINT E {E:.5f} r {q[0]/A2B:.4f} A angle {lab(q):.2f}{extra} |g| {onp.abs(r.jac).max():.1e} {time.time()-t0:.0f}s', flush=True)
    onp.save(f'opt_{mol}_{level}_{core}.npy', onp.concatenate([q, x]))

def run(mol, level, core):
    t0 = time.time()
    if mol == 'h2o':
        Zs = [8., 1, 1]; q0 = onp.array([1.81, onp.radians(100.)]); Rs = onp.array(g_h2o(q0))
        m = hydride_model(8, Rs[1:], [unit([0.8, 0, -0.6]), unit([-0.8, 0, -0.6])], level, core)
        E, q, x, r = optimise_joint(m, Zs, g_h2o, q0)
        print(f'H2O {level:5s} core{core} nprim {m.nprim:3d} npar {len(x):3d} E {E:.5f} r {q[0]/A2B:.4f} A angle {onp.degrees(q[1]):7.2f}  nit {r.nit} {time.time()-t0:.0f}s', flush=True)
        onp.save(f'opt_h2o_{level}_{core}.npy', onp.concatenate([q, x]))
    if mol == 'nh3':
        Zs = [7., 1, 1, 1]; q0 = onp.array([1.91, onp.radians(68.)]); Rs = onp.array(g_nh3(q0))
        m = hydride_model(7, Rs[1:], [onp.array([0, 0, 1.])], level, core)
        E, q, x, r = optimise_joint(m, Zs, g_nh3, q0)
        qp0 = onp.array([1.88]); Rp = onp.array(g_nh3_planar(qp0))
        mp = hydride_model(7, Rp[1:], [onp.array([0, 0, 1.])], level, core)
        Ep, qp, xp, rp = optimise_joint(mp, Zs, g_nh3_planar, qp0)
        # also start planar from pyramidal solution
        Ep2, qp2, xp2, rp2 = optimise_joint(m, Zs, g_nh3_planar, q[:1], x0=x)
        Ep = min(Ep, Ep2)
        print(f'NH3 {level:5s} core{core} nprim {m.nprim:3d} npar {len(x):3d} E {E:.5f} r {q[0]/A2B:.4f} A HNH {hnh(q[1]):7.2f} inversion barrier {(Ep-E)*KCAL:7.2f} kcal/mol (planar r {qp[0]/A2B:.4f})  nit {r.nit} {time.time()-t0:.0f}s', flush=True)
        onp.save(f'opt_nh3_{level}_{core}.npy', onp.concatenate([q, x]))
    if mol == 'ch4':
        Zs = [6., 1, 1, 1, 1]
        rs = onp.random.RandomState(1); q0 = (2.05 * TD + 0.25 * rs.randn(4, 3)).ravel()   # distorted start, no symmetry imposed
        Rs = onp.array(g_ch4(q0))
        m = hydride_model(6, Rs[1:], [], level, core)
        E, q, x, r = optimise_joint(m, Zs, g_ch4, q0)
        R = onp.array(g_ch4(q)); rr = onp.linalg.norm(R[1:], axis=1) / A2B
        angs = [ang(R[i], R[0], R[j]) for i in range(1, 5) for j in range(i + 1, 5)]
        print(f'CH4 {level:5s} core{core} nprim {m.nprim:3d} npar {len(x):3d} E {E:.5f} r {rr.min():.4f}-{rr.max():.4f} A HCH {min(angs):.2f}-{max(angs):.2f}  nit {r.nit} {time.time()-t0:.0f}s', flush=True)
        onp.save(f'opt_ch4_{level}_{core}.npy', onp.concatenate([q, x]))

if __name__ == '__main__':
    mol = sys.argv[1]; core = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    for level in sys.argv[2].split(','):
        if len(sys.argv) > 4: scan(mol, level, core)
        else: run(mol, level, core)
