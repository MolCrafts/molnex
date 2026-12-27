"""Linear-algebra checks only: second-order (block-pair) correction to the atom-pinched functional,
canonical energy F = max_mu [Omega(mu) + mu N], torsion in a toy sp tight-binding ethane."""
import numpy as np
from scipy.optimize import minimize_scalar

def levels(H, blocks, mu):
    X = H - mu * np.eye(len(H)); M = X @ X
    ev = [np.linalg.eigh(M[np.ix_(b, b)]) for b in blocks]
    l0 = sum(np.sqrt(w.clip(0)).sum() for w, _ in ev)
    l2 = 0.0
    for i in range(len(blocks)):
        for k in range(i + 1, len(blocks)):
            C = ev[i][1].T @ M[np.ix_(blocks[i], blocks[k])] @ ev[k][1]
            sa, sb = np.sqrt(ev[i][0].clip(1e-12))[:, None], np.sqrt(ev[k][0].clip(1e-12))[None]
            l2 += (C**2 / (2 * sa * sb * (sa + sb))).sum()
    t = np.trace(X)
    return 0.5 * t - 0.5 * l0, 0.5 * t - 0.5 * (l0 - l2)          # Omega_0 (lower bound), Omega_2

def canonical(H, blocks, N, order):
    w = np.linalg.eigvalsh(H)
    f = lambda mu: -(levels(H, blocks, mu)[order] + mu * N)
    r = minimize_scalar(f, bounds=(w[0] - 1, w[-1] + 1), method="bounded", options={"xatol": 1e-10})
    return -r.fun, r.x

def chain(n, closed):
    H = np.zeros((n, n))
    for i in range(n - 1 + closed): H[i, (i + 1) % n] = H[(i + 1) % n, i] = -1
    return H
print("pi systems, half filling, energy per spin (exact | atom level | + pair correction)")
for name, H in (("ethylene", chain(2, 0)), ("butadiene", chain(4, 0)), ("hexatriene", chain(6, 0)), ("benzene", chain(6, 1)), ("cyclobutadiene", chain(4, 1))):
    n = len(H); bl = [[i] for i in range(n)]; ex = np.sort(np.linalg.eigvalsh(H))[: n // 2].sum()
    print("  %-15s %.4f | %.4f | %.4f" % (name, ex, canonical(H, bl, n // 2, 0)[0], canonical(H, bl, n // 2, 1)[0]))

def sk(e, ss, sp, pps, ppp):
    """4x4 Slater-Koster block between two sp atoms, e = unit vector from first to second."""
    B = np.zeros((4, 4)); B[0, 0] = ss; B[0, 1:] = sp * e; B[1:, 0] = -sp * e
    B[1:, 1:] = ppp * np.eye(3) + (pps - ppp) * np.outer(e, e); return B

def ethane(phi, es=-1.0, ep=0.4, eh=-0.2, a=-0.9, b=1.4, cc=(-0.8, 1.0, 1.3, -0.45)):
    t = np.radians(111.0); H = np.zeros((14, 14)); H[0, 0] = H[4, 4] = es
    for o in (1, 2, 3, 5, 6, 7): H[o, o] = ep
    B = sk(np.array([0, 0, 1.0]), *cc); H[:4, 4:8] = B; H[4:8, :4] = B.T
    for c, sgn, off in ((0, -1, 0.0), (1, 1, phi)):
        for k in range(3):
            az = np.radians(120 * k + off); e = np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), -sgn * np.cos(t) * -1 if False else sgn * -np.cos(t)])
            j = 8 + 3 * c + k; v = np.r_[a, b * e]; H[4 * c:4 * c + 4, j] = v; H[j, 4 * c:4 * c + 4] = v; H[j, j] = eh
    return H, [[0, 1, 2, 3], [4, 5, 6, 7]] + [[i] for i in range(8, 14)]
print("toy ethane, 7 occupied levels: torsion profile relative to 60 deg (exact | atom level | + pair correction), gap check")
ref = None
for phi in (60, 45, 30, 15, 0):
    H, bl = ethane(phi); w = np.linalg.eigvalsh(H); ex = w[:7].sum()
    e0, mu0 = canonical(H, bl, 7, 0); e2, mu2 = canonical(H, bl, 7, 1)
    if ref is None: ref = (ex, e0, e2); print("  absolute at 60: %.5f | %.5f | %.5f   gap %.3f  mu0 %.3f mu2 %.3f (levels %.3f, %.3f)" % (ex, e0, e2, w[7] - w[6], mu0, mu2, w[6], w[7]))
    print("  phi=%2d  %+.5f | %+.5f | %+.5f" % (phi, ex - ref[0], e0 - ref[1], e2 - ref[2]))
rng = np.random.default_rng(1); bad = 0
for _ in range(300):
    n = 8; H = rng.normal(size=(n, n)); H = H + H.T; bl = [[0, 1, 2], [3, 4], [5], [6, 7]]; N = int(rng.integers(1, n))
    bad += canonical(H, bl, N, 0)[0] > np.linalg.eigvalsh(H)[:N].sum() + 1e-7
print("canonical lower bound violated in %d of 300 random cases" % bad)
