"""T1: mathematical identities behind the Lewis-ensemble (determinantal dimer) functional.
(a) tree identity  Z_det-dimer = det(1 - iH) = det(1+H^2)^(1/2) for matrix-valued sites (rank-1 bond blocks)
(b) cavity/Bethe matrix recursion reproduces it exactly on trees
(c) gauge average: <det(1 - i H_phi)>_phi = Pauli-determinantal dimer sum on a loopy graph
(d) Coulson-type integral: sum|eps| = (2/pi) int dx ln Z_match(w=t^2/x^2)  (trees) ; acyclic reference on rings
(e) Hubbard-dimer identity: U/2 - sqrt(U^2/4+4t^2) = -(2/pi) int dx ln(1 + t^2/(x^2+U^2/16))
"""
import numpy as np, itertools
from scipy.integrate import quad
from vb_lib import *
rng = np.random.default_rng(0)

def brute_det_dimer(dims, bonds):
    """bonds: list of (i,j,u,v,w): rank-1 dimer with half-bond vectors u in V_i, v in V_j, weight w.
    Z = sum_{B} prod_{e in B} w_e prod_i det Gram_i(B_i)"""
    Z = 0.0
    for r in range(len(bonds) + 1):
        for B in itertools.combinations(range(len(bonds)), r):
            val = 1.0
            vecs = {i: [] for i in range(len(dims))}
            for b in B:
                i, j, u, v, w = bonds[b]
                val *= w; vecs[i].append(u); vecs[j].append(v)
            for i, L in vecs.items():
                if L:
                    A = np.array(L); val *= np.linalg.det(A @ A.T)
            Z += val
    return Z

def build_H(dims, bonds, phases=None):
    off = np.concatenate([[0], np.cumsum(dims)])
    H = np.zeros((off[-1], off[-1]), complex)
    for b, (i, j, u, v, w) in enumerate(bonds):
        ph = 1.0 if phases is None else phases[b]
        blk = np.sqrt(w) * np.outer(u, v) * ph
        H[off[i]:off[i+1], off[j]:off[j+1]] += blk
        H[off[j]:off[j+1], off[i]:off[i+1]] += blk.conj().T
    return H

def cavity_logZ(dims, bonds, depth):
    n = len(dims)
    nb = {i: [] for i in range(n)}
    for (i, j, u, v, w) in bonds:
        nb[i].append((j, w, u, v)); nb[j].append((i, w, v, u))
    # scalar message m[j->i] = availability of j's half-bond toward i
    m = {(j, i): 1.0 for j in nb for (i, *_ ) in nb[j]}
    def Mmat(i, excl, m):
        M = np.zeros((dims[i], dims[i]))
        for (k, w, ui, vk) in nb[i]:
            if k != excl: M += w * m[(k, i)] * (vk @ vk) ** 0 * np.outer(ui, ui)
        return M
    for _ in range(depth):
        new = {}
        for j in nb:
            for (i, w, uj, vi) in nb[j]:
                new[(j, i)] = uj @ np.linalg.solve(np.eye(dims[j]) + Mmat(j, i, m), uj)
        m = new
    lz = sum(np.linalg.slogdet(np.eye(dims[i]) + Mmat(i, None, m))[1] for i in nb)
    for (i, j, u, v, w) in bonds:
        lz -= np.log(1 + w * m[(i, j)] * m[(j, i)])
    return lz

print("(a,b) random trees with 4-dim / 1-dim sites")
for trial in range(3):
    n = 7; dims = [4 if rng.random() < 0.5 else 1 for _ in range(n)]
    bonds = []
    for i in range(1, n):
        j = rng.integers(0, i)
        bonds.append((i, j, rng.normal(size=dims[i]), rng.normal(size=dims[j]), rng.uniform(0.5, 3)))
    Zb = brute_det_dimer(dims, bonds)
    H = build_H(dims, bonds)
    Zd = np.linalg.det(np.eye(len(H)) - 1j * H)
    Zs = np.sqrt(np.linalg.det(np.eye(len(H)) + H @ H).real)
    print(f"  brute {Zb:.8f}  det(1-iH) {Zd.real:.8f}{Zd.imag:+.1e}i  sqrt det(1+H^2) {Zs:.8f}  cavity(depth n) {np.exp(cavity_logZ(dims,bonds,n)):.8f}")

print("(c) gauge average on loopy graphs (triangle, square; mixed 4-/1-dim sites), Z_5 phases per bond")
for name, edges, dims in [("triangle", [(0,1),(1,2),(0,2)], [4,4,1]), ("square", [(0,1),(1,2),(2,3),(0,3)], [4,1,4,4])]:
    bonds = [(i, j, rng.normal(size=dims[i]), rng.normal(size=dims[j]), rng.uniform(0.5, 3)) for i, j in edges]
    Zb = brute_det_dimer(dims, bonds)
    q = 5; acc = 0
    for ph in itertools.product(range(q), repeat=len(bonds)):
        H = build_H(dims, bonds, np.exp(2j * np.pi * np.array(ph) / q))
        acc += np.linalg.det(np.eye(len(H)) - 1j * H)
    acc /= q ** len(bonds)
    H = build_H(dims, bonds)
    print(f"  {name}: brute {Zb:.8f}  gauge-avg {acc.real:.8f}{acc.imag:+.1e}i   no-average |det(1-iH)| {abs(np.linalg.det(np.eye(len(H))-1j*H)):.6f}")

print("(d) Coulson integral of the monomer-dimer free energy  (t=1)")
def coulson(n, edges):
    f = lambda x: np.log(matchZ(n, {e: 1.0 / x**2 for e in edges}))
    return 2 / np.pi * (quad(f, 0, 1, limit=200)[0] + quad(f, 1, np.inf, limit=200)[0])
def huckel(n, edges):
    A = np.zeros((n, n))
    for i, j in edges: A[i, j] = A[j, i] = 1
    return np.abs(np.linalg.eigvalsh(A)).sum()
for name, n, edges in [("ethylene", 2, list(chain(2))), ("allyl", 3, list(chain(3))), ("butadiene", 4, list(chain(4))),
                       ("hexatriene", 6, list(chain(6))), ("triangle", 3, list(ring(3))), ("cyclobutadiene", 4, list(ring(4))), ("benzene", 6, list(ring(6)))]:
    a, b = coulson(n, edges), huckel(n, edges)
    print(f"  {name:15s} matching-integral {a:.4f}   Hueckel sum|eps| {b:.4f}   diff(TRE) {b-a:+.4f}")

print("(e) Hubbard dimer identity")
for U in [0.0, 2.0, 8.0]:
    th = U / 4
    val = -2 / np.pi * quad(lambda x: np.log(1 + 1.0 / (x * x + th * th)), 0, np.inf)[0]
    print(f"  U={U}: integral {val:.6f}  exact {hub_dimer(1.0,U):.6f}   ED {hubbard(2,[(0,1,1.0)],U):.6f}")
