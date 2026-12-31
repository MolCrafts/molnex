"""T6: locality of the cavity (Bethe) evaluation: error of ln Z after d synchronous sweeps (each sweep = one 4x4 solve per directed bond).
(a) scalar: chains/rings/naphthalene for weak and strong bond weights; (b) matrix sites: hexane-like tree (exact = det formula)."""
import numpy as np
from vb_lib import *
print("(a) scalar monomer-dimer: |lnZ_BP(d) - lnZ_exact| / n_sites")
naph = {**ring(10), (0, 5): 1.0}
for name, n, g in [("chain-10", 10, chain(10)), ("benzene", 6, ring(6)), ("square", 4, ring(4)), ("triangle", 3, ring(3)), ("naphthalene", 10, naph)]:
    for w in [1.0, 20.0, 400.0]:
        ex = np.log(matchZ(n, {e: w for e in g}))
        errs = [abs(bp_logZ(n, {e: w for e in g}, d) - ex) / n for d in (1, 2, 3, 4, 6, 10, 40)]
        print(f"  {name:12s} w={w:6.1f}  d=1,2,3,4,6,10,40: " + " ".join(f"{e:8.1e}" for e in errs))
print("  dimerised chain-10 (strong w=400 on odd bonds, weak w=20 on even: a Lewis-localised sigma/pi skeleton)")
g = {(i, i + 1): (400.0 if i % 2 == 0 else 20.0) for i in range(9)}
ex = np.log(matchZ(10, g)); print("   ", " ".join(f"{abs(bp_logZ(10, g, d)-ex)/10:8.1e}" for d in (1, 2, 3, 4, 6, 10)))

def cavity_logZ(dims, bonds, depth):
    n = len(dims); nb = {i: [] for i in range(n)}
    for (i, j, u, v, w) in bonds:
        nb[i].append((j, w, u)); nb[j].append((i, w, v))
    m = {(j, i): 1.0 for j in nb for (i, *_ ) in nb[j]}
    def M(i, excl, m):
        A = np.zeros((dims[i], dims[i]))
        for (k, w, ui) in nb[i]:
            if k != excl: A += w * m[(k, i)] * np.outer(ui, ui)
        return A
    for _ in range(depth):
        m = {(j, i): uj @ np.linalg.solve(np.eye(dims[j]) + M(j, i, m), uj) for j in nb for (i, w, uj) in nb[j]}
    lz = sum(np.linalg.slogdet(np.eye(dims[i]) + M(i, None, m))[1] for i in nb)
    return lz - sum(np.log(1 + w * m[(i, j)] * m[(j, i)]) for (i, j, u, v, w) in bonds)
print("\n(b) hexane-like tree, C=(s,p) 4-dim with tetrahedral sp3 half-bonds, H 1-dim; ln w_CC=6, ln w_CH=5")
tet = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]) / np.sqrt(3)
hyb = lambda n: np.concatenate([[0.5], np.sqrt(0.75) * n])
rng = np.random.default_rng(0)
for jitter in [0.0, 0.3]:
    nC = 6; dims = [4] * nC; bonds = []; slot = [0] * nC
    dirs = []
    for c in range(nC):
        d = tet + jitter * rng.normal(size=(4, 3)); dirs.append(d / np.linalg.norm(d, axis=1)[:, None])
    for c in range(nC - 1):
        bonds.append((c, c + 1, hyb(dirs[c][slot[c]]), hyb(dirs[c + 1][slot[c + 1]]), np.e ** 6)); slot[c] += 1; slot[c + 1] += 1
    for c in range(nC):
        while slot[c] < 4:
            dims.append(1); bonds.append((c, len(dims) - 1, hyb(dirs[c][slot[c]]), np.ones(1), np.e ** 5)); slot[c] += 1
    off = np.concatenate([[0], np.cumsum(dims)]); H = np.zeros((off[-1], off[-1]))
    for (i, j, u, v, w) in bonds:
        H[off[i]:off[i+1], off[j]:off[j+1]] = np.sqrt(w) * np.outer(u, v); H[off[j]:off[j+1], off[i]:off[i+1]] = np.sqrt(w) * np.outer(v, u)
    ex = 0.5 * np.linalg.slogdet(np.eye(len(H)) + H @ H)[1]
    print(f"  angular jitter {jitter}: lnZ_exact={ex:.4f} ; error per atom at d=1..6: " + " ".join(f"{abs(cavity_logZ(dims,bonds,d)-ex)/len(dims):8.1e}" for d in range(1, 7)))

print("\n(c) same as (a) but messages initialised at the local self-consistent guess m0 = (sqrt(1+4S)-1)/(2S), S = sum of competing weights")
def bp_logZ_init(n, wts, depth):
    nb = {i: {} for i in range(n)}
    for (i, j), w in wts.items(): nb[i][j] = w; nb[j][i] = w
    m = {}
    for i in nb:
        for j in nb[i]:
            S = sum(nb[i][k] for k in nb[i] if k != j); m[(i, j)] = 1.0 if S == 0 else (np.sqrt(1 + 4 * S) - 1) / (2 * S)
    for _ in range(depth):
        m = {(i, j): 1.0 / (1.0 + sum(nb[i][k] * m[(k, i)] for k in nb[i] if k != j)) for (i, j) in m}
    lz = sum(np.log(1.0 + sum(nb[i][k] * m[(k, i)] for k in nb[i])) for i in nb)
    return lz - sum(np.log(1.0 + w * m[(i, j)] * m[(j, i)]) for (i, j), w in wts.items())
for name, n, g in [("chain-10", 10, chain(10)), ("benzene", 6, ring(6)), ("square", 4, ring(4)), ("naphthalene", 10, naph)]:
    for w in [20.0, 400.0]:
        ex = np.log(matchZ(n, {e: w for e in g}))
        print(f"  {name:12s} w={w:6.1f}  d=0,1,2,3,4,6: " + " ".join(f"{abs(bp_logZ_init(n, {e: w for e in g}, d)-ex)/n:8.1e}" for d in (0, 1, 2, 3, 4, 6)))
print("  (residual on rings = intrinsic Bethe error: the cavity recursion does not see the two Kekule structures of a ring)")
