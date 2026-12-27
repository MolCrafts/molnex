"""Closed shells only: exact Tr(S^-1 H) vs local formulas; 3-body non-additivity; bounds."""
import numpy as np, itertools
from lib import *
P = dict(He=dict(norb=1, es=-24.6, lam=0.5, **{'as': 3 ** 0.5}),
         Ne=dict(norb=4, es=-48.5, ep=-21.6, lam=0.45, **{'as': 2.2, 'ap': 2.4}))
PY = None
def closed_forms(H, S, bl):
    N = len(S); Sg = S - np.eye(N); Hoff = H - pinch(H, bl); eps = pinch(H, bl)
    S2 = Sg @ Sg; S3 = S2 @ Sg
    out = {}
    out['exact'] = np.trace(np.linalg.solve(S, H))
    out['pair2'] = np.trace(H) + np.trace(pinch(S2, bl) @ eps) - np.trace(Sg @ Hoff)
    e2 = e3 = 0.0
    for b in bl:
        ix = np.ix_(b, b); I = np.eye(len(b))
        T = I - S2[ix]; num = eps[ix] - (Sg @ Hoff)[ix]
        e2 += np.trace(np.linalg.solve(T, num))
        T3 = T + S3[ix]; num3 = num + (S2 @ Hoff)[ix] - 0*I
        # careful: (S2 @ Hoff)_ii contains j=k?  S2 has diagonal blocks -> term s_ij s_ji h_ii' is zero since Hoff_ii=0; but
        # S2_ii Hoff_ik is not in the ii block.  Only genuine i-j-k-i triangles survive.  OK.
        e3 += np.trace(np.linalg.solve(T3, num3))
    out['star'] = e2; out['star+tri'] = e3
    # cavity (two-level continued fraction, exact on trees) + triangle
    ec = 0.0; na = len(bl)
    for i, b in enumerate(bl):
        I = np.eye(len(b)); T = I + S3[np.ix_(b, b)]; num = eps[np.ix_(b, b)] + (S2 @ Hoff)[np.ix_(b, b)]
        for j, c in enumerate(bl):
            if j == i: continue
            g = np.eye(len(c))
            for k, d in enumerate(bl):
                if k in (i, j): continue
                g = g - Sg[np.ix_(c, d)] @ Sg[np.ix_(d, c)]
            g = np.linalg.inv(g); sij = Sg[np.ix_(b, c)]
            T = T - sij @ g @ sij.T; num = num - sij @ g @ Hoff[np.ix_(c, b)]
        ec += np.trace(np.linalg.solve(T, num))
    out['cav+tri'] = ec
    return out
def threebody(pos, kinds, f):
    n = len(kinds); tot = f(pos, kinds)
    one = sum(f(pos[[i]], [kinds[i]]) for i in range(n))
    two = sum(f(pos[[i, j]], [kinds[i], kinds[j]]) - f(pos[[i]], [kinds[i]]) - f(pos[[j]], [kinds[j]]) for i, j in itertools.combinations(range(n), 2))
    return tot - one, tot - one - two
def run(kind, geoms, K=1.75):
    for name, pos in geoms:
        pos = np.array(pos, float); kinds = [kind] * len(pos)
        res = {}
        for key in ('exact', 'pair2', 'star', 'star+tri', 'cav+tri'):
            res[key] = threebody(pos, kinds, lambda p, k: closed_forms(*build(p, k, P, K))[key])
        H, S, bl = build(pos, kinds, P, K)
        smax = np.abs(S - np.eye(len(S))).max()
        print("%-22s smax=%.3f | Eint exact %9.4f pair2 %9.4f star %9.4f star+tri %9.4f cav+tri %9.4f | 3-body exact %9.5f pair2 %9.5f star %9.5f star+tri %9.5f cav+tri %9.5f"
              % (name, smax, res['exact'][0], res['pair2'][0], res['star'][0], res['star+tri'][0], res['cav+tri'][0],
                 res['exact'][1], res['pair2'][1], res['star'][1], res['star+tri'][1], res['cav+tri'][1]))
tri = lambda r: [[0, 0, 0], [r, 0, 0], [r / 2, r * 3 ** .5 / 2, 0]]
lin = lambda r: [[0, 0, 0], [r, 0, 0], [2 * r, 0, 0]]
tet = lambda r: [[0, 0, 0], [r, 0, 0], [r / 2, r * 3 ** .5 / 2, 0], [r / 2, r * 3 ** .5 / 6, r * (2 / 3) ** .5]]
print("== s-only closed shells (He-like), WH K=1.75, energies eV per spin ==")
run('He', [("dimer r=%.1f" % r, [[0, 0, 0], [r, 0, 0]]) for r in (1.2, 1.6, 2.0, 2.6)])
run('He', [("triangle r=%.1f" % r, tri(r)) for r in (1.2, 1.6, 2.0, 2.6)])
run('He', [("linear r=%.1f" % r, lin(r)) for r in (1.2, 1.6, 2.0)])
run('He', [("tetrahedron r=%.1f" % r, tet(r)) for r in (1.6, 2.0)])
print("analytic 3rd-order 3-body for triangle: 6(K-1) eps s^3:")
for r in (1.2, 1.6, 2.0, 2.6):
    s = 3 * np.exp(-r / .5); print("   r=%.1f s=%.4f  %.5f" % (r, s, 6 * .75 * -24.6 * s ** 3))
print("== sp closed shells (Ne-like, 4 filled orbitals) ==")
run('Ne', [("dimer r=%.1f" % r, [[0, 0, 0], [r, 0, 0]]) for r in (1.8, 2.2, 2.6)])
run('Ne', [("triangle r=%.1f" % r, tri(r)) for r in (1.8, 2.2, 2.6)])
run('Ne', [("linear r=%.1f" % r, lin(r)) for r in (1.8, 2.2)])
# ---- bounds on random overlap matrices ----
rng = np.random.default_rng(1); worst = {k: 1e9 for k in ('TrSinv>=star+tri', 'TrSinv>=star', 'TrSinv-N>=-logdet', '-logdet>=0', 'TrSinv>=N+pair')}
viol_star = 0; n = 0
for _ in range(4000):
    na = rng.integers(2, 6); norbs = rng.integers(1, 5, na); bl = blocks_of(norbs); N = sum(norbs)
    A = rng.normal(size=(N, N)) * rng.uniform(0.02, 0.25); Sg = A + A.T; Sg -= pinch(Sg, bl); S = np.eye(N) + Sg
    if np.linalg.eigvalsh(S).min() < 0.05: continue
    n += 1; S2 = Sg @ Sg; S3 = S2 @ Sg; ti = np.trace(np.linalg.inv(S)); st = st3 = 0; ok = True
    for b in bl:
        ix = np.ix_(b, b); I = np.eye(len(b)); T = I - S2[ix]; T3 = T + S3[ix]
        if np.linalg.eigvalsh(T3).min() <= 0 or np.linalg.eigvalsh(T).min() <= 0: ok = False; break
        st += np.trace(np.linalg.inv(T)); st3 += np.trace(np.linalg.inv(T3))
    if not ok: continue
    ld = -np.linalg.slogdet(S)[1]
    worst['TrSinv>=star+tri'] = min(worst['TrSinv>=star+tri'], ti - st3)
    worst['TrSinv>=star'] = min(worst['TrSinv>=star'], ti - st); viol_star += ti < st - 1e-12
    worst['TrSinv-N>=-logdet'] = min(worst['TrSinv-N>=-logdet'], ti - N - ld)
    worst['-logdet>=0'] = min(worst['-logdet>=0'], ld)
    worst['TrSinv>=N+pair'] = min(worst['TrSinv>=N+pair'], ti - N - (np.trace(S2) - np.trace(S3)))
print("random S (%d samples): min slack of each inequality:" % n, {k: float('%.3g' % v) for k, v in worst.items()}, "star violations:", viol_star)
