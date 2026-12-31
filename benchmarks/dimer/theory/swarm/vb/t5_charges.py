"""T5b: variational charge coupling.  One orbital per site, on-site energy eps_i (= electronegativity + electrostatic potential).
Bond Mayer weight from the EXACT heteronuclear Hubbard dimer:  W_ij = exp(-(E2(eps_i,eps_j) - eps_i - eps_j)/theta) - 1
E(eps) = sum eps_i - theta ln sum_matchings prod W ;   electron population n_i = dE/d eps_i (Hellmann-Feynman analogue).
Tests: populations vs exact ED; concavity of E in eps (=> positive charge response => stable coupling to 1/2 q J q)."""
import numpy as np
from vb_lib import *
def e2(ei, ej, t, U):
    r2 = np.sqrt(2) * t
    return np.linalg.eigvalsh(np.array([[ei + ej, -r2, -r2], [-r2, 2 * ei + U, 0], [-r2, 0, 2 * ej + U]]))[0]
def E_ens(n, hop, U, eps, th):
    w = {(i, j): np.expm1(-(e2(eps[i], eps[j], t, U) - eps[i] - eps[j]) / th) for i, j, t in hop}
    return eps.sum() - th * np.log(matchZ(n, w))
def grad(f, x, h=1e-5):
    g = np.zeros(len(x))
    for k in range(len(x)):
        d = np.zeros(len(x)); d[k] = h; g[k] = (f(x + d) - f(x - d)) / (2 * h)
    return g
def hess(f, x, h=1e-3):
    n = len(x); Hs = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            da = np.zeros(n); da[a] = h; db = np.zeros(n); db[b] = h
            Hs[a, b] = (f(x + da + db) - f(x + da - db) - f(x - da + db) + f(x - da - db)) / (4 * h * h)
    return Hs
U = 4.0
print("heteronuclear dimer (exact by construction) and dissociation: populations n_A (eps_A=-1, eps_B=+1, U=4)")
for t in [1.0, 0.3, 0.05]:
    eps = np.array([-1.0, 1.0]); ex = hubbard(2, [(0,1,t)], U, eps, return_vec=True)[1]
    print(f"  t={t}: exact n={np.round(ex,4)}  ensemble n={np.round(grad(lambda e: E_ens(2,[(0,1,t)],U,e,0.8),eps),4)}")
cases = [("A-B-A chain", 3, [(0,1,1.),(1,2,1.)], np.array([0.5,-1.0,0.5])),
         ("A-B-A-B chain", 4, [(0,1,1.),(1,2,1.),(2,3,1.)], np.array([0.75,-0.75,0.75,-0.75])),
         ("push-pull butadiene", 4, [(0,1,1.),(1,2,.8),(2,3,1.)], np.array([-1.0,0,0,1.0])),
         ("(AB)3 ring (borazine-like)", 6, [(i,(i+1)%6,1.) for i in range(6)], np.array([0.75,-0.75]*3)),
         ("star AB3", 4, [(0,1,1.),(0,2,1.),(0,3,1.)], np.array([-1.5,0.5,0.5,0.5]))]
th = 0.8353  # resonance theta from t3 (U/t=4, homonuclear H3 fit) -- no refit
for name, n, hop, eps in cases:
    eex, dens = hubbard(n, hop, U, eps, return_vec=True)
    f = lambda e: E_ens(n, hop, U, e, th)
    g = grad(f, eps); Hs = hess(f, eps)
    # exact charge susceptibility for comparison
    Hex = hess(lambda e: hubbard(n, hop, U, e), eps)
    print(f"\n{name}: E exact {eex:.4f}  ensemble {f(eps):.4f}")
    print(f"   n exact    {np.round(dens,3)}\n   n ensemble {np.round(g,3)}")
    print(f"   Hessian d2E/deps2 eigenvalues: ensemble {np.round(np.linalg.eigvalsh(Hs),4)}  exact {np.round(np.linalg.eigvalsh(Hex),4)}")
# brute scan for concavity violations
rng = np.random.default_rng(1); worst = -1e9
for trial in range(60):
    n = 4; hop = [(0,1,rng.uniform(.05,2)),(1,2,rng.uniform(.05,2)),(2,3,rng.uniform(.05,2)),(0,3,rng.uniform(0,2))]
    eps = rng.normal(size=n) * 1.5
    worst = max(worst, np.linalg.eigvalsh(hess(lambda e: E_ens(n, hop, U, e, rng_th), eps)).max() if (rng_th := rng.uniform(.2, 2)) else 0)
print(f"\nrandom 4-ring scan (60 samples): largest Hessian eigenvalue of E(eps) = {worst:.2e}  (<= ~0 means concave)")
