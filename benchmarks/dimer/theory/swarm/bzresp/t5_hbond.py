"""Task 5: hydrogen-bond-like closed-shell -> antibonding charge transfer.  Toy water dimer of swarm/pauli (extended-Hueckel type, with overlap).
The functional is fed the exact Loewdin Hamiltonian X = S^-1/2 (H - mu S) S^-1/2 (as the '@Lex' columns of swarm/pauli), atoms as blocks (O: 4, H: 1),
graph = all non-zero blocks (dense: every pair of the 6 atoms).  Energies eV per spin, as in swarm/pauli.
  tree : cover-tree (Bethe) part only          zeta : + log det(1 - R) (all loops of the 6-atom graph)
  intra: loops inside each molecule only are resummed (zeta of each monomer's own messages), the intermolecular bonds are tree-like
  tri  : + one holonomy term log det(1 - w) per triangle and orientation (20 triangles; local three-centre terms)      cyc4: triangles and 4-cycles"""
import numpy as np, importlib.util, os, sys
from lib import *
np.set_printoptions(precision=4, suppress=True, linewidth=220)
spec = importlib.util.spec_from_file_location("pauli_lib", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pauli", "lib.py"))
pl = importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)
P = dict(H=dict(norb=1, es=-13.6, lam=0.6, **{'as': 1.435}), O=dict(norb=4, es=-32.3, ep=-14.8, lam=0.5, **{'as': 1.53, 'ap': 1.32})); K = 1.75
A = lambda *x: np.array(x, float)
th = np.radians(104.5 / 2); w1 = A([0, 0, 0], [.96 * np.sin(th), 0, .96 * np.cos(th)], [-.96 * np.sin(th), 0, .96 * np.cos(th)])
def rot_to(v_from, v_to, X):
    a = v_from / np.linalg.norm(v_from); b = v_to / np.linalg.norm(v_to); v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-12: return X.copy()
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3) + vx + vx @ vx / (1 + c)
    return X @ R.T
donor = rot_to(w1[1], A(1, 0, 0), w1); acc = rot_to(A(0, 0, 1), A(np.cos(np.radians(50)), 0, np.sin(np.radians(50))), w1)
kin = ['O', 'H', 'H'] * 2
def getX(r, mu):
    H, S, bl = pl.build(np.vstack([donor, acc + A(r, 0, 0)]), kin, P, K); L = pl.lowdin_exact(S); X = L @ (H - mu * S) @ L
    return (X + X.T) / 2, bl
H, S, bl = pl.build(np.vstack([donor, acc + A(50., 0, 0)]), kin, P, K); w = pl.exact_levels(H, S); mu = 0.5 * (w[7] + w[8])
print("mu = %.3f (HOMO %.2f, LUMO %.2f at separation)" % (mu, w[7], w[8]))
DON = list(range(6))          # orbitals of the proton donor molecule (first water)
def mk(X, bl, tol=1e-9, intra_only=False):
    eps = [X[np.ix_(b, b)] for b in bl]; hop = {}
    for i in range(len(bl)):
        for j in range(len(bl)):
            if i != j and np.abs(X[np.ix_(bl[i], bl[j])]).max() > tol and not (intra_only and (i < 3) != (j < 3)): hop[(i, j)] = X[np.ix_(bl[i], bl[j])]
    return MBZ(eps, hop, 16, 0.0, ny=96, c=10.0)
def cycles(n, L):
    out = []
    def dfs(path):
        if len(path) >= 3 and path[1] < path[-1]: out.append(tuple(path))
        if len(path) < L:
            for w in range(path[0] + 1, n):
                if w not in path: dfs(path + [w])
    for s0 in range(n): dfs([s0])
    return out
def hol(b, g, cyc):
    tot = 0.0
    for c in cyc:
        if any((c[k], c[(k + 1) % len(c)]) not in b.idx for k in range(len(c))): continue
        for o in (list(c), list(c)[::-1]):
            M = None
            for k in range(len(o)):
                i, j = o[k], o[(k + 1) % len(o)]; blk = g[b.idx[(i, j)]] @ b.hop[(i, j)]
                M = blk if M is None else M @ blk
            tot = tot + np.linalg.slogdet(np.eye(M.shape[-1])[None] - M)[1]
    return tot
def omega_bz(X, bl, T, mode, damp=0.0):
    """grand potential per spin = (Tr X - Tr|X|)/2"""
    b = mk(X, bl)
    if mode == "tree": t = b.run(None, T, grad=False, damp=damp)["trabs"]
    elif mode == "zeta": t = b.run(None, T, grad=False, loops=True, damp=damp)["trabs"]
    elif mode in ("tri", "cyc4"):
        r = b.run(None, T, grad=False, damp=damp); t = r["trabs"] + 2 / np.pi * np.sum(b.w * hol(b, b.gl, cycles(6, 3 if mode == "tri" else 4)))
    else:   # intra: full-graph tree part + zeta restricted to the intramolecular subgraph, evaluated with the full-graph messages
        r = b.run(None, T, grad=False, damp=damp); t = r["trabs"]
        g = b.gl; z = 0.0
        for mol in (range(0, 3), range(3, 6)):
            ed = [e for e, (i, j) in enumerate(b.de) if i in mol and j in mol]
            dm = [b.dims[b.de[e][1]] for e in ed]; off = np.r_[0, np.cumsum(dm)]; R = np.zeros((len(b.y), off[-1], off[-1]), complex)
            for a_, e in enumerate(ed):
                i, j = b.de[e]
                for b_, f in enumerate(ed):
                    j2, k = b.de[f]
                    if j2 == j and k != i: R[:, off[a_]:off[a_ + 1], off[b_]:off[b_ + 1]] = g[f] @ b.hop[(j, k)]
            z = z + np.linalg.slogdet(np.eye(off[-1])[None] - R)[1]
        t = t + 2 / np.pi * np.sum(b.w * z)
    omega_bz.conv = getattr(b, "dlt", 0.0)
    return 0.5 * (np.trace(X) - t)
def with_ct(fun, X):
    """value and electrons (both spins) on the donor molecule: N_D = 2 dOmega/dv_D"""
    h = 1e-4; D = np.zeros(len(X)); D[DON] = 1.0
    return fun(X), (fun(X + h * np.diag(D)) - fun(X - h * np.diag(D))) / (2 * h) * 2
rs = (2.2, 2.5, 2.8, 3.2, 3.8)
cols = [("exact", lambda X, bl: pl.E_exact_orth(X)), ("pinch", pl.E_pinch), ("ppx", pl.E_ppx), ("hub", pl.E_hub)]
for T in (0, 1, 2, 3, None):
    for mode in ("tree", "intra", "tri", "cyc4", "zeta"):
        cols.append(("%s T=%s" % (mode, "inf" if T is None else T), (lambda T, mode: lambda X, bl: omega_bz(X, bl, T, mode, damp=0.3 if T is None else 0.0))(T, mode)))
X0, bl = getX(50.0, mu); ref = {}
print("monomer-pair absolute error vs exact (eV per spin), r = 50:")
for n, f in cols:
    ref[n] = with_ct(lambda X: f(X, bl), X0)
    print("   %-11s Omega %+.4f  (err %+.4f)  N_donor %.4f %s" % (n, ref[n][0], ref[n][0] - ref["exact"][0], ref[n][1], ("  [message residual %.0e]" % omega_bz.conv) if "inf" in n else ""))
print("\nE_int(r) = Omega(r) - Omega(50)  (eV per spin)   and   dN_donor(r) = electrons gained by the proton-donor molecule (both spins)")
print("   col        " + "".join("   r=%.1f: E_int   dN_don " % r for r in rs))
res = {}
for n, f in cols:
    row = []
    for r in rs:
        X, bl = getX(r, mu); v = with_ct(lambda X: f(X, bl), X); row.append((v[0] - ref[n][0], v[1] - ref[n][1]))
    res[n] = row
    print("   %-11s" % n + "".join("   %+9.4f %+8.4f     " % x for x in row))
print("\nratio to exact at r = 2.5 / 2.8:  " + "  ".join("%s %.2f/%.2f" % (n, res[n][1][0] / res["exact"][1][0], res[n][2][0] / res["exact"][2][0]) for n, _ in cols[1:]))
print("transferred charge / exact at r = 2.5 / 2.8:  " + "  ".join("%s %.2f/%.2f" % (n, res[n][1][1] / res["exact"][1][1], res[n][2][1] / res["exact"][2][1]) for n, _ in cols[1:]))
