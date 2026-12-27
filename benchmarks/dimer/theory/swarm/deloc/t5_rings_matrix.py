import numpy as np
from lib import *
print("A. uniform rings: tree (=N*4/pi) + closed-form loop term  dE = -(8/pi) int_0^inf cosh(th) Re log(1-(-i)^N e^{-N th}) dth")
x, w = np.polynomial.legendre.leggauss(400); 
def loopN(N, ph=None):
    # theta = s^3/(1-s) mapping to tame log at 0
    s = 0.5*(x+1); th = s**3/(1-s); dth = (3*s**2/(1-s) + s**3/(1-s)**2)*0.5*w
    ok = th < 300/N; th = th[ok]; dth = dth[ok]
    hol = (-1j)**N*np.exp(-N*th)
    return -(8/np.pi)*np.sum(dth*np.cosh(th)*np.log(1-hol).real)
print("  N    exact     tree     loop   tree+loop   analytic(-4/sin or -4/tan)")
for N in (4, 6, 8, 10, 12, 14, 16, 18, 20):
    E = exact(ring(N))[0]; an = -4/np.sin(np.pi/N) if N % 4 == 2 else -4/np.tan(np.pi/N)
    print(f" {N:2d} {E:9.5f} {-4*N/np.pi:9.5f} {loopN(N):8.5f} {-4*N/np.pi+loopN(N):9.5f}  {an:9.5f}")

print("\nB. matrix-valued (d orbitals per site) unicyclic identity: log det(z-H) = site - bond + sum_orient log det(1 - holonomy)")
rng = np.random.default_rng(1)
for (n, d) in [(5, 2), (6, 4), (4, 3)]:
    h = [(lambda a: (a+a.T)/2)(rng.normal(size=(d, d))) for _ in range(n)]
    Tm = [rng.normal(size=(d, d))*0.7 for _ in range(n)]          # T[k]: block H[k, k+1]
    H = np.zeros((n*d, n*d))
    for k in range(n):
        H[k*d:(k+1)*d, k*d:(k+1)*d] = h[k]; l = (k+1) % n
        H[k*d:(k+1)*d, l*d:(l+1)*d] += Tm[k]; H[l*d:(l+1)*d, k*d:(k+1)*d] += Tm[k].T
    z = 0.37j; I = np.eye(d)
    gf = [np.linalg.inv(z*I-h[k]) for k in range(n)]   # gf[k] = g_{k->k+1} (fed by k-1)
    gb = [np.linalg.inv(z*I-h[k]) for k in range(n)]   # gb[k] = g_{k->k-1} (fed by k+1)
    for it in range(4000):
        gf = [np.linalg.inv(z*I - h[k] - Tm[k-1].T @ gf[k-1] @ Tm[k-1]) for k in range(n)]
        gb = [np.linalg.inv(z*I - h[k] - Tm[k] @ gb[(k+1) % n] @ Tm[k].T) for k in range(n)]
    ld = lambda M: np.log(np.linalg.det(M))
    site = sum(ld(z*I - h[k] - Tm[k-1].T @ gf[k-1] @ Tm[k-1] - Tm[k] @ gb[(k+1) % n] @ Tm[k].T) for k in range(n))
    bond = sum(ld(I - Tm[k] @ gb[(k+1) % n] @ Tm[k].T @ gf[k]) for k in range(n))
    hf = I.copy(); hb = I.copy()
    for k in range(n): hf = hf @ gf[k] @ Tm[k]
    for k in reversed(range(n)): hb = hb @ gb[(k+1) % n] @ Tm[k].T
    rhs = site - bond + ld(I - hf) + ld(I - hb); lhs = ld(z*np.eye(n*d) - H)
    print(f"  ring n={n}, d={d}:  |exp(lhs-rhs)-1| = {abs(np.exp(lhs-rhs)-1):.2e}   (without loop term: {abs(np.exp(lhs-site+bond)-1):.2e})")

print("\nC. closed-form certificate: Lam = tree-level |X| elements (diag, 1-hop, 2-hop) from cavity path products -> rigorous bound E >= TrX - G(Lam)")
def G(Lam, X):
    lam, U = np.linalg.eigh(Lam)
    lam = np.maximum(lam, 1e-7)      # floor: any PD Lam is a valid certificate
    W = U.T @ X @ U; return 0.5*lam.sum() + (W**2/(lam[:, None]+lam[None, :])).sum()
def lam_tree(H, mu, T=None, ny=96, hops=2, images=None):
    b = BZ(H, mu); y, w = nodes(ny); z = 1j*y; g = b.messages(z, T); n = b.n; X = b.X
    A = np.zeros((n, len(y)), complex); np.add.at(A, b.dst, b.t2[:, None]*g)
    Gd = 1/(z[None, :] - b.eps[:, None] - A)
    L = np.zeros((n, n))
    for i in range(n): L[i, i] = 2/np.pi*np.sum(w*(1 + y*Gd[i].imag))
    for (i, j) in b.de:
        if hops >= 1: L[i, j] += 2/np.pi*np.sum(w*y*(g[b.idx[(i, j)]]*X[i, j]*Gd[j]).imag)
        for (j2, k) in b.de:
            if j2 == j and k != i:
                L[i, k] += 2/np.pi*np.sum(w*y*(g[b.idx[(i, j)]]*X[i, j]*g[b.idx[(j, k)]]*X[j, k]*Gd[k]).imag)
    if images:
        cyc = b.cycles() if images == 'all' else [c for c in b.cycles() if len(c) <= images]
        r = b.t[:, None]*g
        for c0 in cyc:
            for c in (list(c0), list(c0)[::-1]):
                Lc = len(c); rr = [r[b.idx[(c[s], c[(s+1) % Lc])]] for s in range(Lc)]
                wv = np.prod(rr, axis=0)
                for p in range(Lc):
                    i = c[p]; P = np.ones(len(y), complex)
                    for d in range(Lc):
                        k = c[(p+d) % Lc]
                        if d <= 2: L[i, k] += 2/np.pi*np.sum(w*y*(P*wv/(1-wv)*Gd[k]).imag)
                        elif d >= Lc-2: L[i, k] += 2/np.pi*np.sum(w*y*(P/(1-wv)*Gd[k]).imag)
                        P = P*rr[(p+d) % Lc]
    return (L+L.T)/2
def trunc(H, mu):
    X = H - mu*np.eye(len(H)); w, U = np.linalg.eigh(X); A = (U*np.abs(w)) @ U.T
    mask = (np.abs(X) > 0) | (np.abs(X @ X) > 1e-12); return A*mask
from scipy.optimize import minimize
def star(H, mu):
    X = H - mu*np.eye(len(H))
    f = lambda s: 0.5*np.exp(s).sum() + (X**2/(np.exp(s)[:, None]+np.exp(s)[None, :])).sum()
    return minimize(f, np.zeros(len(H)), method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10)).fun
mols = [("C12 dimer .1", chain(12,.1)), ("styrene", styrene()), ("biphenyl 45", biphenyl(45)), ("pyridine h=1.5", pyridine(1.5)), ("butadiene", chain(4)), ("hexatriene", chain(6)), ("C12 chain", chain(12)), ("benzene", ring(6)), ("cyclobutadiene", ring(4)), ("C8 ring", ring(8)),
        ("naphthalene", naphthalene()), ("azulene", azulene()), ("pentalene", pentalene()), ("fulvene", fulvene()),
        ("biphenyl 0", biphenyl(0)), ("biphenyl 90", biphenyl(90)), ("pyridine h=0.5", pyridine(0.5))]
print(f"  {'system':15s} {'exact':>9s} {'star* opt':>10s} {'Lam=tree T0':>12s} {'Lam=tree conv':>13s} {'Lam=trunc|X|':>13s} {'+img T0':>11s} {'+img T2':>11s} {'+img conv':>11s}  (all are lower bounds when defined; eigenvalues of Lam floored at 1e-7)")
for name, H in mols:
    E, mu, gap = exact(H); X = H - mu*np.eye(len(H)); c = np.trace(H)
    v = [c - star(H, mu), c - G(lam_tree(H, mu, T=0), X), c - G(lam_tree(H, mu), X), c - G(trunc(H, mu), X), c - G(lam_tree(H, mu, T=0, images='all'), X), c - G(lam_tree(H, mu, T=2, images='all'), X), c - G(lam_tree(H, mu, images='all'), X)]
    print(f"  {name:15s} {E:9.4f} " + f"{v[0]:10.4f} {v[1]:12.4f} {v[2]:13.4f} {v[3]:13.4f} {v[4]:11.4f} {v[5]:11.4f} {v[6]:11.4f}")
