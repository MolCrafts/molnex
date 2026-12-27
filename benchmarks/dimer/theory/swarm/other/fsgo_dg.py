"""(1) One-Newton-step amortisation.  (2) Contracted ('double Gaussian') pair orbitals: does the
derived pair functional recover lone-pair angles once each pair has 2 floating primitives?"""
import numpy as np, sys
from fsgo import *
from fsgo_mols import *
from scipy.optimize import minimize

def energy_c(c, a, C, Zs, Rs):
    S, T, V, eri, P, p = integrals(c, a, Zs, Rs)
    So = C @ S @ C.T
    D = 2 * C.T @ np.linalg.inv(So) @ C
    return np.sum(D * (T + V)) + 0.5 * np.einsum('ijkl,ij,kl->', eri, D, D) - 0.25 * np.einsum('ilkj,ij,kl->', eri, D, D) + vnn(Zs, Rs)

def newton_test():
    d = 1.087 * A2B / np.sqrt(3)
    Rs0 = np.array([[0, 0, 0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]]); Zs = np.array([6., 1, 1, 1, 1])
    c0, a0 = guess(Zs, Rs0, [(0, i) for i in range(1, 5)], {})
    e0, c, a = optimise(c0, a0, Zs, Rs0)
    frac = np.linalg.norm(c[1]) / np.linalg.norm(Rs0[1])
    print('CH4 single C-H stretch: scale  relaxed  transported  transported+1 Newton step (kcal/mol)')
    for s in [0.85, 0.92, 1.08, 1.15, 1.3, 1.5]:
        Rs = Rs0.copy(); Rs[1] *= s
        ct = c.copy(); ct[1] = frac * Rs[1]
        f = lambda x: energy(*unpack(x, 5), Zs, Rs)
        x0 = pack(ct, a); g = csgrad(f, x0); n = len(x0); H = np.zeros((n, n)); h = 1e-4
        for i in range(n):
            xp = x0.copy(); xp[i] += h; xm = x0.copy(); xm[i] -= h
            H[i] = (csgrad(f, xp) - csgrad(f, xm)) / (2 * h)
        H = 0.5 * (H + H.T)
        w, U = np.linalg.eigh(H); w = np.maximum(w, 1e-3)
        dx = -U @ ((U.T @ g) / w)
        en = f(x0 + dx).real; e2 = f(x0).real + 0.5 * g @ dx
        er, _, _ = optimise(ct, a, Zs, Rs)
        print(f'  {s:5.2f} {(er - e0) * HART2KCAL:8.2f} {(f(x0).real - e0) * HART2KCAL:8.2f} {(en - e0) * HART2KCAL:8.2f}  (2nd-order estimate {(e2 - e0) * HART2KCAL:8.2f})')

def dg_molecule(Zs, Rs_fn, q0, nb, nl, label, seeds):
    """core single Gaussian + each valence pair = 2 primitives (inner tight near heavy atom, outer). nuclei params q."""
    def build(x):
        nq = len(q0); q = x[:nq]; Rs = Rs_fn(q)
        ng = 1 + 2 * (nb + nl)
        c = x[nq:nq + 3 * ng].reshape(ng, 3); a = np.exp(x[nq + 3 * ng:nq + 4 * ng]); k = x[nq + 4 * ng:]
        C = np.zeros((1 + nb + nl, ng), dtype=x.dtype); C[0, 0] = 1
        for i in range(nb + nl):
            C[1 + i, 1 + 2 * i] = 1; C[1 + i, 2 + 2 * i] = k[i]
        return c, a, C, Rs
    f = lambda x: energy_c(*build(x)[:3], Zs, build(x)[3])
    best = None
    for x0 in seeds:
        r = minimize(lambda x: f(x).real, x0, jac=lambda x: csgrad(f, x), method='BFGS', options=dict(gtol=1e-6, maxiter=1500))
        if best is None or r.fun < best.fun: best = r
    return best, build

if __name__ == '__main__':
    if sys.argv[1] == 'newton': newton_test()
    if sys.argv[1] == 'h2o':
        Zs = np.array([8., 1, 1])
        def Rs_fn(q):
            r, t = q[0], q[1] / 2
            return np.array([[0 * r, 0 * r, 0 * r], [0 * r, r * np.sin(t), r * np.cos(t)], [0 * r, -r * np.sin(t), r * np.cos(t)]])
        seeds = []
        for th0, lpd in [(105, 0.5), (95, 0.3)]:
            q0 = np.array([1.8, np.radians(th0)]); Rs = Rs_fn(q0)
            c = [Rs[0]]; a = [17.3]; k = []
            for H in (1, 2):
                c += [Rs[0] + 0.25 * (Rs[H] - Rs[0]), Rs[0] + 0.7 * (Rs[H] - Rs[0])]; a += [1.5, 0.4]; k.append(0.8)
            for sgn in (1, -1):
                dvec = np.array([sgn * 0.8, 0, -0.6])
                c += [Rs[0] + lpd * dvec, Rs[0] - 0.3 * lpd * dvec]; a += [0.6, 1.2]; k.append(-0.4)
            seeds.append(np.concatenate([q0, np.array(c).ravel(), np.log(a), k]))
        best, build = dg_molecule(Zs, Rs_fn, q0, 2, 2, 'H2O', seeds)
        c, a, C, Rs = build(best.x)
        print('H2O double-Gaussian pair model: E', best.fun, 'r_OH (A)', best.x[0] / A2B, 'angle', np.degrees(best.x[1]))
        print('  primitives: dist from O', np.round(np.linalg.norm(c - Rs[0], axis=1), 3), 'exps', np.round(a, 3), 'contraction k', np.round(best.x[-4:], 3))
        print('  (single-Gaussian: E=-64.291, 0.881 A, 89.0 deg; RHF/6-31G*: -76.011, 0.947 A, 105.5 deg)')
