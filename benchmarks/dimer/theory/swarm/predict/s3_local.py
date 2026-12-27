"""3. locality: response of optimal blocks to a geometry change k bonds away; energy error of a k-bond receptive field."""
import numpy as np
from plib import *
from collections import deque
def gdist(nat, bonds, src):
    adj = [[] for _ in range(nat)]
    for i, j in bonds: adj[i].append(j); adj[j].append(i)
    d = np.full(nat, 99); dq = deque()
    for s in src: d[s] = 0; dq.append(s)
    while dq:
        a = dq.popleft()
        for b in adj[a]:
            if d[b] > d[a] + 1: d[b] = d[a] + 1; dq.append(b)
    return d
def absX(q):
    w, v = np.linalg.eigh(q.X); return (v * np.abs(w)) @ v.T
def run(name, g0, g1, src, tau):
    """src: atoms whose H blocks change (the perturbed bond's two atoms)."""
    q0 = Sys(*g0, tau=tau); q1 = Sys(*g1, tau=tau); nat = len(q0.sp); d = gdist(nat, q0.bonds, src)
    dH = np.abs(q1.X - q0.X); ch = [(i, j) for i, j in q0.bonds if np.abs(q0.blk(dH, i, j)).max() > 1e-12]
    print('\n%s  tau=%.0e   changed H blocks: bonds %s   dE_exact %.3f kcal/mol, dE_bond* %.3f' % (name, tau, ch, (q1.Eex - q0.Eex) * KCAL, (q1.E - q0.E) * KCAL))
    A0, A1 = absX(q0), absX(q1); rows = {}
    for i in range(nat):
        if q0.sp[i] == 'H': continue
        rows.setdefault(('atom', d[i]), []).append((np.linalg.norm(q0.blk(q1.Lam - q0.Lam, i, i)) / np.linalg.norm(q0.blk(q0.Lam, i, i)), np.linalg.norm(q0.blk(A1 - A0, i, i)) / np.linalg.norm(q0.blk(A0, i, i))))
    for i, j in q0.bonds:
        if q0.sp[i] == 'H' or q0.sp[j] == 'H': continue
        rows.setdefault(('CC pair', min(d[i], d[j])), []).append((np.linalg.norm(q0.blk(q1.Lam - q0.Lam, i, j)) / np.linalg.norm(q0.blk(q0.Lam, i, j)), np.linalg.norm(q0.blk(A1 - A0, i, j)) / np.linalg.norm(q0.blk(A0, i, j))))
    print('   relative change of heavy-atom blocks vs graph distance k from the perturbed bond   [optimal sparse Lam | exact |X| block]')
    for kind in ('atom', 'CC pair'):
        ks = sorted(k for t, k in rows if t == kind)
        print('   %-8s ' % kind + '  '.join('k=%d: %.1e|%.1e' % (k, max(r[0] for r in rows[(kind, k)]), max(r[1] for r in rows[(kind, k)])) for k in ks))
    # receptive-field test: new Lam only on blocks whose atoms are both within k bonds, old Lam elsewhere
    out = []
    for k in range(0, 6):
        L = q0.Lam.copy()
        for i in range(nat):
            if d[i] <= k: L[np.ix_(q0.blocks[i], q0.blocks[i])] = q1.blk(q1.Lam, i, i)
        for i, j in q0.bonds:
            if max(d[i], d[j]) <= k:
                L[np.ix_(q0.blocks[i], q0.blocks[j])] = q1.blk(q1.Lam, i, j); L[np.ix_(q0.blocks[j], q0.blocks[i])] = q1.blk(q1.Lam, j, i)
        e = q1.Eof(L); out.append('k=%d: %+.3f' % (k, (e - q1.E) * KCAL) if np.isfinite(e) else 'k=%d: notPD' % k)
    print('   energy error (kcal/mol) at the new geometry if only blocks within k bonds are updated: ' + '  '.join(out))
for tau in ((1e-2, 1e-3) if __name__ == "__main__" else ()):
    # conjugated chain: twist the terminal CH2 by 30 deg (changes only the two terminal C-H blocks; source atoms: C0 and its H)
    g0 = polyene(8); g1 = polyene(8, 30.0); hs = [j if i == 0 else i for i, j in g0[2] if 0 in (i, j) and g0[0][j if i == 0 else i] == 'H']
    run('polyene C8H10: terminal CH2 twisted 30 deg', g0, g1, [0] + hs, tau)
    # stretch terminal C0-C1 bond by 0.1 A (rigid shift of C0 and its H's)
    x = g0[1].copy(); u = unit(x[0] - x[1]); x[[0] + hs] += 0.1 * u
    run('polyene C8H10: terminal C=C stretched 0.1 A', g0, (g0[0], x, g0[2]), [0, 1], tau)
    g0 = alkane(8); hs = [j if i == 0 else i for i, j in g0[2] if 0 in (i, j) and g0[0][j if i == 0 else i] == 'H']
    x = g0[1].copy(); u = unit(x[0] - x[1]); x[[0] + hs] += 0.1 * u
    run('alkane C8H18: terminal C-C stretched 0.1 A', g0, (g0[0], x, g0[2]), [0, 1], tau)
    x = g0[1].copy(); x[hs[0]] += 0.15 * unit(np.array([0.3, 0.5, 1.0]))
    run('alkane C8H18: one terminal H displaced 0.15 A', g0, (g0[0], x, g0[2]), [0, hs[0]], tau)
