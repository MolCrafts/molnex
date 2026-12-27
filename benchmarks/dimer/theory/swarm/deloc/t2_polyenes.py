import numpy as np, lib
from lib import *
def alpha(fun, N, delta, F=0.01):
    x = np.arange(N) - (N-1)/2
    e = [fun(chain(N, delta, eps=s*F*x)) for s in (-1, 0, 1)]
    return (-(e[0]+e[2]-2*e[1])/F**2 if fun is not star else np.nan), e[1]
def ex(H): return np.trace(H) - trabs_exact(H)
def bz(T, term):
    def f(H):
        lib.TERM = term; return energy(H, mu=0.0, T=T, loops=None, ny=96)
    return f
def star(H):
    """atom-diagonal certificate (star*/LM-1), mu=0: min_l 1/2 sum l + sum_ab |W|^2/(l_a+l_b) incl. on-site"""
    from scipy.optimize import minimize
    n = len(H)
    def G(s):
        l = np.exp(s); return 0.5*l.sum() + (H**2/(l[:, None]+l[None, :])).sum()
    r = minimize(G, np.zeros(n), method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10))
    return np.trace(H) - r.fun
for delta in (0.0, 0.1, 0.2):
    print(f"\n=== polyenes, delta = {delta}: E/N and alpha_xx (units 1/|beta|, bond length 1); mu=0, both spins ===")
    cols = [("exact", ex), ("star*", star), ("T0", bz(0, 1)), ("T0p2", bz(0, 2)), ("T1", bz(1, 1)), ("T2", bz(2, 1)), ("T4", bz(4, 1)), ("T8", bz(8, 1)), ("T2p2", bz(2, 2)), ("T4p2", bz(4, 2)), ("T0p4", bz(0, 4)), ("T1p4", bz(1, 4)), ("T2p4", bz(2, 4)), ("T4p4", bz(4, 4))]
    cols = cols[:4]+cols[-4:]+cols[4:-4]
    print(" N  " + " ".join(f"{'E/N '+c:>10s}" for c, _ in cols[:5]) + " | " + " ".join(f"{'a '+c:>9s}" for c, _ in cols) + " | N^3/12pi")
    for N in (4, 6, 8, 10, 12, 16, 20, 24):
        res = [alpha(f, N, delta) for _, f in cols]
        print(f"{N:2d}  " + " ".join(f"{r[1]/N:10.5f}" for r in res[:5]) + " | " + " ".join(f"{r[0]:9.3f}" for r in res) + f" | {N**3/12/np.pi:8.2f}")
