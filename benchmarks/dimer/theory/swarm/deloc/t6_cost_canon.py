import numpy as np, time, lib
from lib import *
from scipy.optimize import minimize_scalar
print("A. quadrature nodes needed (BZ, T=0, zeta): E(ny) - E(ny=96)")
mols = [("benzene", ring(6)), ("cyclobutadiene", ring(4)), ("naphthalene", naphthalene()), ("C12 chain", chain(12)), ("pyridine", pyridine(0.5)), ("azulene", azulene())]
for name, H in mols:
    mu = exact(H)[1]; ref = energy(H, mu=mu, T=0, ny=96)
    print(f"  {name:15s} " + " ".join(f"ny={n}: {energy(H, mu=mu, T=0, ny=n)-ref:+.1e}" for n in (6, 8, 12, 16, 24, 32)))
print("\nB. canonical protocol without exact input: E = max_mu [ TrX - Tr|X|_BZ + mu*N_el ]  (T=0 and converged), vs exact")
for name, H in [("benzene", ring(6)), ("pyridine h=0.5", pyridine(0.5)), ("pyridine h=1.5", pyridine(1.5)), ("fulvene", fulvene()), ("azulene", azulene()), ("naphthalene", naphthalene()), ("pentalene", pentalene()), ("C5 anion (6e)", ring(5)), ("C7 cation (6e)", ring(7))]:
    n = len(H); nel = 6 if name.startswith("C") else n
    E, mu0, gap = exact(H, nel); out = []
    for T in (0, None):
        f = lambda mu: -(np.trace(H) - mu*n - trabs(H, mu, T=T, ny=48) + mu*nel)
        r = minimize_scalar(f, bounds=(-1.5, 1.5), method='bounded', options=dict(xatol=1e-5)); out += [-r.fun, r.x]
    print(f"  {name:15s} exact {E:9.4f} (mu {mu0:+.3f}, gap {gap:.3f}) | T=0: {out[0]:9.4f} at mu {out[1]:+.3f} | conv: {out[2]:9.4f} at mu {out[3]:+.3f}")
print("\nC. timing (this unoptimised numpy code), ny=16, T=2, per molecule")
for name, H in [("naphthalene", naphthalene()), ("C24 chain", chain(24))]:
    b = BZ(H); cyc = b.cycles(); t0 = time.time()
    for _ in range(20): energy(H, mu=0.0, T=2, ny=16, loops='cycles', cyc=cyc)
    t1 = time.time(); 
    for _ in range(20): np.linalg.eigvalsh(H)
    print(f"  {name}: BZ {1e3*(t1-t0)/20:.2f} ms (incl. python setup), eigvalsh {1e3*(time.time()-t1)/20:.3f} ms")
