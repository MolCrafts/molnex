"""Toy sp-TB butadiene C4H6 (same Harrison-like parameters as toy ethylene), twist about the central C-C bond.
Grand potential at fixed mu = exact mid-gap (so exact Omega + mu N = E(N)); all local values are lower bounds except pair2.
22 orbitals, 11 occupied per spin. Energies relative to planar (eV, per spin)."""
import sys, numpy as np
from lib import *
def rot(axis, ang):
    k = axis / np.linalg.norm(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
def c4h6(phi, es=-17.5, ep=-9.0, eh=-13.6, a=-6.5, b=-6.2, cc=(-5.0, 4.7, 5.5, -1.55), single=1.0):
    d = lambda t: np.array([np.cos(np.radians(t)), np.sin(np.radians(t)), 0.0])
    C = [np.zeros(3)]; C.append(C[0] + d(30)); C.append(C[1] + d(-30)); C.append(C[2] + d(30))
    Hs = [(0, C[0] + d(150)), (0, C[0] + d(270)), (1, C[1] + d(90)), (2, C[2] + d(270)), (3, C[3] + d(90)), (3, C[3] + d(-30))]
    R = rot(C[2] - C[1], np.radians(phi)); mv = lambda p: C[2] + R @ (p - C[2])
    C[3] = mv(C[3]); Hs = [(c, mv(p) if c >= 2 else p) for c, p in Hs]
    n = 22; H = np.zeros((n, n)); blocks = [list(range(4 * i, 4 * i + 4)) for i in range(4)] + [[16 + k] for k in range(6)]
    for i in range(4): H[4 * i, 4 * i] = es; H[4*i+1, 4*i+1] = H[4*i+2, 4*i+2] = H[4*i+3, 4*i+3] = ep
    for i in range(3):
        e = C[i + 1] - C[i]; e /= np.linalg.norm(e); B = sk(e, *cc) * (single if i == 1 else 1.0)
        H[np.ix_(blocks[i], blocks[i + 1])] = B; H[np.ix_(blocks[i + 1], blocks[i])] = B.T
    bonds = [blocks[i] + blocks[i + 1] for i in range(3)]
    for k, (c, p) in enumerate(Hs):
        e = p - C[c]; e /= np.linalg.norm(e); v = np.r_[a, b * e]; H[blocks[c], 16 + k] = v; H[16 + k, blocks[c]] = v; H[16 + k, 16 + k] = eh
        bonds.append(blocks[c] + [16 + k])
    nbh = []
    for i in range(4):
        s = set(blocks[i])
        for j in range(len(blocks)):
            if j != i and np.abs(H[np.ix_(blocks[i], blocks[j])]).max() > 0: s |= set(blocks[j])
        nbh.append(sorted(s))
    return H, blocks, bonds, nbh
if __name__ == "__main__":
    N = 11; ref = None
    names = ["atom", "pair2", "Kry2", "Kry3", "star*", "bond*", "nbh*"]
    print("phi   gap    exact   " + " ".join("%9s" % k for k in names))
    for phi in (0.0, 30, 60, 90):
        H, at, bo, nb = c4h6(phi); w = np.linalg.eigvalsh(H); mu = 0.5 * (w[N - 1] + w[N]); X = H - mu * np.eye(len(H))
        om = lambda t: 0.5 * np.trace(X) - 0.5 * t + mu * N
        row = [w[:N].sum(), om(atom_level(X, at)), om(pair2(X, at)), om(krylov2(X, at)), om(krylov2(X, at, 3)), om(share_min(X, at)[0]), om(share_min(X, bo)[0]), om(share_min(X, nb)[0])]
        if ref is None: ref = row; print("abs       %9.4f " % row[0] + " ".join("%9.4f" % v for v in row[1:]))
        print("%4.0f %5.2f %+9.4f " % (phi, w[N] - w[N - 1], row[0] - ref[0]) + " ".join("%+9.4f" % (v - r) for v, r in zip(row[1:], ref[1:]))); sys.stdout.flush()
