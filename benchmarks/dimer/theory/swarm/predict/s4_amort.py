"""4. amortisation without a network: equivariant matrix-word least squares for the certificate blocks; polishing steps.
Model: Lam_block = sum_{f,sector} c[f,sector] * Proj_sector( F_f ),  F_f = O(3)-equivariant matrix words built from LOCAL blocks of X = H - mu:
  D_i = X_ii, S_i = sum_j X_ij X_ji (second moment), A_i = sqrt(D_i^2 + S_i) (atom-level closed form), Q_i = sum_j X_ij A_j^-1 X_ji, ... (<= 2 bonds)
Coefficients are shared per element / per pair type. Plain numpy lstsq."""
import numpy as np, sys, time
from plib import *
rng = np.random.default_rng(4)
TAU = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-2

def inv(A): return np.linalg.inv(A)
def syl(Ai, Aj, C):
    wi, vi = np.linalg.eigh(Ai); wj, vj = np.linalg.eigh(Aj); return vi @ ((vi.T @ C @ vj) / (wi[:, None] + wj[None, :])) @ vj.T
def local_mats(q):
    nat = len(q.sp); nb = [[] for _ in range(nat)]
    for i, j in q.bonds: nb[i].append(j); nb[j].append(i)
    B = lambda i, j: q.blk(q.X, i, j)
    D = [B(i, i) for i in range(nat)]; S = [sum(B(i, j) @ B(j, i) for j in nb[i]) for i in range(nat)]
    A = [psqrt(D[i] @ D[i] + S[i]) for i in range(nat)]; Ai = [inv(a) for a in A]
    Q = [sum(B(i, j) @ Ai[j] @ B(j, i) for j in nb[i]) for i in range(nat)]
    R = [sum(B(i, j) @ A[j] @ B(j, i) for j in nb[i]) for i in range(nat)]
    T = [sum(B(i, j) @ D[j] @ B(j, i) for j in nb[i]) for i in range(nat)]
    F = [sum(B(i, j) @ S[j] @ B(j, i) for j in nb[i]) for i in range(nat)]
    return dict(D=D, S=S, A=A, Ai=Ai, Q=Q, R=R, T=T, F=F)
def sym(a, b): return a @ b + b @ a
def atom_feats(m, i, quad):
    g = lambda k: m[k][i]; I = np.eye(len(g('D')))
    f = [I, g('D'), g('A'), g('Ai'), g('S'), g('Q'), g('R'), g('T'), g('F')]
    if quad:
        core = [g('D'), g('A'), g('Ai'), g('S'), g('Q')]
        f += [sym(core[a], core[b]) for a in range(5) for b in range(a, 5) if not (a == 1 and b == 2)]
    return f
def pair_feats(q, m, i, j, quad):
    B = q.blk(q.X, i, j); g = lambda k, a: m[k][a]
    f = [B, g('D', i) @ B, B @ g('D', j), g('A', i) @ B, B @ g('A', j), g('Ai', i) @ B, B @ g('Ai', j), g('S', i) @ B, B @ g('S', j), g('Q', i) @ B, B @ g('Q', j),
         syl(g('A', i), g('A', j), B), syl(g('A', i), g('A', j), g('D', i) @ B + B @ g('D', j))]
    if quad:
        for a in ('D', 'Ai', 'Q', 'S', 'A'):
            for b in ('D', 'Ai', 'Q', 'S', 'A'): f.append(g(a, i) @ B @ g(b, j))
        f += [syl(g('A', i), g('A', j), g('S', i) @ B + B @ g('S', j)), syl(g('A', i), g('A', j), g('Q', i) @ B + B @ g('Q', j)), g('R', i) @ B, B @ g('R', j), g('T', i) @ B, B @ g('T', j)]
    return f
def sectors(M):
    """equivariant projections. 4x4: ss, sp, ps, pp-trace, pp-traceless-sym, pp-antisym ; 4x1: s, p ; 1x1: itself"""
    if M.shape == (1, 1): return [M]
    out = []
    if M.shape == (4, 1):
        a = np.zeros_like(M); a[0] = M[0]; b = M - a; return [a, b]
    z = lambda: np.zeros((4, 4))
    a = z(); a[0, 0] = M[0, 0]; b = z(); b[0, 1:] = M[0, 1:]; c = z(); c[1:, 0] = M[1:, 0]
    P = M[1:, 1:]; d = z(); d[1:, 1:] = np.eye(3) * np.trace(P) / 3; e = z(); e[1:, 1:] = 0.5 * (P + P.T) - np.eye(3) * np.trace(P) / 3; f = z(); f[1:, 1:] = 0.5 * (P - P.T)
    return [a, b, c, d, e, f]
def design(q, quad):
    """dict key -> list of (design matrix [nentries, ncols], target vector, (i,j))"""
    m = local_mats(q); out = {}
    for i, s in enumerate(q.sp):
        cols = [x.ravel() for f in atom_feats(m, i, quad) for x in sectors(f)]
        out.setdefault(('atom', s), []).append((np.array(cols).T, q.blk(q.Lam, i, i).ravel() if hasattr(q, 'Lam') else None, (i, i)))
    for i, j in q.bonds:
        if q.sp[i] == 'H': i, j = j, i
        for a, b in ((i, j), (j, i)) if q.sp[i] == q.sp[j] else ((i, j),):
            cols = [x.ravel() for f in pair_feats(q, m, a, b, quad) for x in sectors(f)]
            out.setdefault(('pair', q.sp[a], q.sp[b]), []).append((np.array(cols).T, q.blk(q.Lam, a, b).ravel() if hasattr(q, 'Lam') else None, (a, b)))
    return out
def fit(systems, quad, ridge=1e-8):
    acc = {}
    for q in systems:
        for k, lst in design(q, quad).items():
            for Dm, y, _ in lst: acc.setdefault(k, [[], []]); acc[k][0].append(Dm); acc[k][1].append(y)
    model = {}
    for k, (Ds, ys) in acc.items():
        Dm = np.vstack(Ds); y = np.concatenate(ys); sc = np.sqrt((Dm**2).mean(0)); keep = sc > 1e-10; sc[~keep] = 1.0; Dn = Dm / sc
        c = np.linalg.solve(Dn.T @ Dn + ridge * len(y) * np.eye(Dn.shape[1]), Dn.T @ y) / sc; c[~keep] = 0; model[k] = c
        res = Dm @ c - y; model[('info',) + k] = (Dm.shape, np.sqrt((res**2).mean()), np.sqrt((y**2).mean()))
    return model
def predict(q, model, quad):
    L = np.zeros((q.n, q.n)); cnt = np.zeros((q.n, q.n))
    for k, lst in design(q, quad).items():
        for Dm, _, (a, b) in lst:
            blk = (Dm @ model[k]).reshape(len(q.blocks[a]), len(q.blocks[b]))
            L[np.ix_(q.blocks[a], q.blocks[b])] += blk; cnt[np.ix_(q.blocks[a], q.blocks[b])] += 1
            if a != b: L[np.ix_(q.blocks[b], q.blocks[a])] += blk.T; cnt[np.ix_(q.blocks[b], q.blocks[a])] += 1
    L = L / np.maximum(cnt, 1); return 0.5 * (L + L.T)
def safeguard(q, L):
    """if the prediction is not safely positive definite, blend with the closed-form atom-level Lam (always PD)."""
    A0 = lam_atom0(q.X, q.blocks)
    for t in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0):
        Lt = (1 - t) * L + t * A0
        if np.linalg.eigvalsh(Lt)[0] > 0.02: return Lt, t
def polish_newton(q, L, k): return newton(q.X, L, q.idx, TAU, tol=0.0, maxit=k)[0] if k else L
def polish_cheap(q, L, k):
    """k local multiplicative steps Lam <- Lam + a * P[ sym(Lam (U^2-1)) ]/2  (first-order form of sqrt(Lam U^2 Lam)), backtracked."""
    for _ in range(k):
        G, U = G_U(q.X, L); W = U @ U - np.eye(q.n); Dm = 0.25 * (L @ W + W @ L) * q.mask; a = 1.0
        while a > 1e-3:
            if G_U(q.X, L + a * Dm)[0] < G: break
            a *= 0.5
        if a > 1e-3: L = L + a * Dm
    return L
def make(gen, n, sig=0.05):
    out = []
    while len(out) < n:
        try: out.append(Sys(*jitter(*gen(), sig, rng), tau=TAU))
        except AssertionError: pass
    return out
gens = dict(ethylene=lambda: ethylene(rng.uniform(0, 70)), propene=lambda: propene(rng.uniform(0, 40), rng.uniform(0, 120)), methanol=lambda: methanol(rng.uniform(0, 360)),
            butadiene=lambda: butadiene(rng.uniform(0, 180)), formaldehyde=lambda: formaldehyde(rng.uniform(-20, 20)))
t0 = time.time()
train = {k: make(gens[k], n) for k, n in (('ethylene', 120), ('propene', 120), ('methanol', 80), ('butadiene', 60), ('formaldehyde', 60))}
test = {k: make(gens[k], 40) for k in gens}
scans = {'ethylene twist 0/30/60/75': [Sys(*ethylene(p), tau=TAU) for p in (0, 30, 60, 75)],
         'butadiene torsion 180/135/90/45/0': [Sys(*butadiene(t), tau=TAU) for t in (180, 135, 90, 45, 0)],
         'propene C=C twist 0/30/60': [Sys(*propene(p), tau=TAU) for p in (0, 30, 60)],
         'ethylene CC 1.24/1.34/1.44/1.54': [Sys(*ethylene(0, rcc=r), tau=TAU) for r in (1.24, 1.34, 1.44, 1.54)]}
print('gauge tau = %.0e ; datasets built in %.0fs; thermal jitter sigma = 0.05 A per Cartesian' % (TAU, time.time() - t0))
def evaluate(q, model, quad):
    Lp = predict(q, model, quad); rel = np.linalg.norm(Lp - q.Lam) / np.linalg.norm(q.Lam); Ls, t = safeguard(q, Lp); r = {'rel': rel, 'blend': t}
    r['p0'] = (q.E - q.Eof(Ls)) * KCAL
    for k in (1, 2): r['pN%d' % k] = (q.E - q.Eof(polish_newton(q, Ls, k))) * KCAL; r['pC%d' % k] = (q.E - q.Eof(polish_cheap(q, Ls, k))) * KCAL
    return r
def baseline(q):
    A0 = lam_atom0(q.X, q.blocks); r = {'atom': (q.E - q.Eof(A0)) * KCAL}
    for k in (1, 2, 4): r['aN%d' % k] = (q.E - q.Eof(polish_newton(q, A0, k))) * KCAL
    r['star'] = (q.E - Sys(q.sp, q.xyz, q.bonds, pair=False, tau=TAU).E) * KCAL
    return r
def stat(v): v = np.array(v); return '%6.2f±%5.2f' % (v.mean(), v.std())
for trainset in (('ethylene', 'propene', 'methanol'), ('ethylene', 'propene', 'methanol', 'butadiene', 'formaldehyde')):
    print('\n############ training molecules: %s' % ', '.join(trainset))
    tr = sum([train[k] for k in trainset], [])
    for quad in (False, True):
        model = fit(tr, quad); name = 'quadratic' if quad else 'linear'
        print('\n=== %s word basis; fit: ' % name + '; '.join('%s cols %d rows %d rms resid %.3f eV (%.1f%% of rms block entry)' % ('-'.join(k[1:]), v[0][1], v[0][0], v[1], 100 * v[1] / v[2]) for k, v in model.items() if k[0] == 'info'))
        print('  energy looseness E(Lam_opt) - E(Lam) in kcal/mol, mean ± std over 40 held-out thermal geometries (std = relative-energy error within the molecule)')
        print('  %-13s %-5s | %-9s %-5s | %-12s | %-12s %-12s | %-12s %-12s || baselines: %-12s %-12s %-12s %-12s %-12s' % ('molecule', 'seen', 'rel dLam', 'blend', 'predict only', '+1 Newton', '+2 Newton', '+1 cheap', '+2 cheap', 'atom closed', 'atom+1N', 'atom+2N', 'atom+4N', 'star* opt'))
        for k, lst in test.items():
            rs = [evaluate(q, model, quad) for q in lst]; bs = [baseline(q) for q in lst] if not quad or True else None
            print('  %-13s %-5s | %8.3f%% %5.2f | %s | %s %s | %s %s || %s %s %s %s %s' % (k, 'yes' if k in trainset else 'NO', 100 * np.mean([r['rel'] for r in rs]), np.mean([r['blend'] > 0 for r in rs]),
                  stat([r['p0'] for r in rs]), stat([r['pN1'] for r in rs]), stat([r['pN2'] for r in rs]), stat([r['pC1'] for r in rs]), stat([r['pC2'] for r in rs]),
                  stat([b['atom'] for b in bs]), stat([b['aN1'] for b in bs]), stat([b['aN2'] for b in bs]), stat([b['aN4'] for b in bs]), stat([b['star'] for b in bs])))
        print('  scans: relative energies vs first point (kcal/mol): exact | optimal bond* | predicted Lam (0, 1, 2 Newton steps; 2 cheap steps) | atom closed form | star* opt')
        for sn, lst in scans.items():
            ex = np.array([q.Eex for q in lst]) * KCAL; op = np.array([q.E for q in lst]) * KCAL; rs = [evaluate(q, model, quad) for q in lst]; bs = [baseline(q) for q in lst]
            f = lambda v: ' '.join('%6.2f' % x for x in (v - v[0])[1:])
            p0 = op - np.array([r['p0'] for r in rs]); p1 = op - np.array([r['pN1'] for r in rs]); p2 = op - np.array([r['pN2'] for r in rs]); c2 = op - np.array([r['pC2'] for r in rs])
            at = op - np.array([b['atom'] for b in bs]); st = op - np.array([b['star'] for b in bs])
            print('   %-34s exact %s | opt %s | pred0 %s | +1N %s | +2N %s | +2cheap %s | atom %s | star %s   (rel dLam %s%%)' % (sn, f(ex), f(op), f(p0), f(p1), f(p2), f(c2), f(at), f(st), ' '.join('%.1f' % (100 * r['rel']) for r in rs)))
    sys.stdout.flush()
print('total %.0fs' % (time.time() - t0))
