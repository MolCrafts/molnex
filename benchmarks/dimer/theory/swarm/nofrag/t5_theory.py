"""Numerical checks of the statements proved in report.md."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from kernels import T, V
from ogh import Problem, coulomb_matrix
rng = np.random.default_rng(1)
print("1. two-level pair: exact diagonalisation vs closed form (2 electrons, levels 0 and D, hopping t)")
for D, t in [(0.5, 0.05), (0.5, 0.3), (0.1, 0.3), (-0.2, 0.05)]:
    w, v = np.linalg.eigh(np.array([[0, -t], [-t, D]])); E = 2 * w[0]; p = 2 * v[1, 0] ** 2
    print(f"  D={D} t={t}: E {E:.8f} closed {D - np.hypot(D, 2*t):.8f} PT2 {-2*t*t/D:.5f} | p {p:.8f} closed {1 - D/np.hypot(D, 2*t):.8f} PT2 {2*t*t/D**2:.5f} | kinetic functional -2t sqrt(p(2-p)) = {-2*t*np.sqrt(p*(2-p)):.8f} vs <T> {E - D*p:.8f}")
print("2. random many-atom problems: uniqueness, bracket G(s) <= E* <= F(x), bound p <= 2 t^2 / D_eff^2")
ok = True; worst = 1e9
for trial in range(200):
    N = 6; X = rng.normal(size=(N, 3)) * 2.5
    while (np.linalg.norm(X[:, None] - X[None], axis=-1) + 9 * np.eye(N)).min() < 1.5: X = rng.normal(size=(N, 3)) * 2.5
    b = rng.uniform(1.8, 3.0, N); K = coulomb_matrix(X, b); ed = [(i, j) for i in range(N) for j in range(N) if i != j]
    M = np.zeros((N, len(ed)))
    for e, (i, j) in enumerate(ed): M[i, e] = -1; M[j, e] = 1
    pr = Problem(K, rng.normal(size=N) * 0.05, M, np.zeros(len(ed), int), rng.uniform(0.2, 1.0, len(ed)), rng.uniform(0, 0.2, len(ed)))
    x, y, F, gap = pr.solve(); x2, y2, F2, _ = pr.solve(s=rng.normal(size=N) * 0.3)
    s = rng.normal(size=N) * 0.2; xr = np.clip(x * np.exp(rng.normal(size=len(x)) * 0.5), 0, 2)
    Deff = pr.a1 + M.T @ (pr.g + K @ y)
    ok &= abs(F - F2) < 1e-9 and pr.G(s) <= F + 1e-12 and pr.F(xr) >= F - 1e-12 and gap < 1e-9 and bool((x <= 2 * pr.a2**2 / Deff**2 + 1e-12).all() or (Deff <= 0).any())
    worst = min(worst, np.linalg.eigvalsh(K).min())
print("  all 200 passed:", bool(ok), "| min eigenvalue of the Slater Coulomb matrix over trials:", worst)
print("3. symmetric pair (identical atoms): zero net transfer, non-zero energy; QEq/SQE/BCM give zero energy")
K = coulomb_matrix(np.array([[0, 0, 0], [0, 0, 3.5]]), np.array([2.6, 2.6])); M = np.array([[-1, 1], [1, -1.0]])
pr = Problem(K, np.zeros(2), M, np.zeros(2, int), np.full(2, 0.5), np.full(2, 0.05)); x, y, F, gap = pr.solve()
print(f"  p_AB = p_BA = {x[0]:.5f}, net charge {y[0]:.1e}, energy {F:.6f} Ha (2 x (D - sqrt(D^2+4t^2)) = {2*(0.5-np.hypot(0.5,0.1)):.6f})")
print("4. shell model with the cloud's own restoring force: alpha = N^2/k, k = d2/dd2 [-Z N V(d; b)] = Z N b^3/6")
for name, Z, N, b, ref in (("H atom (exact density, b=2)", 1, 1, 2.0, "4.5 exact"), ("H role mean", 1, 1, 2.941, "~2.8 Thole"), ("C", 4, 4, 1.921, "~8.7 Thole"), ("O", 6, 6, 2.620, "~5.7 Thole")):
    h = 1e-3; k = -Z * N * (V(2 * h, b)[0] - 2 * V(h, b)[0] + b / 2) / h**2
    print(f"  {name}: k numeric {k:.4f} (formula {Z*N*b**3/6:.4f}); alpha_shell = {N*N/k:.3f} bohr^3 (reference {ref}); cap of a Slater induced dipole from its own Coulomb self-energy 48/c^3 = {48/b**3:.2f}")
print("5. charge-flow polarizability bound alpha <= sum_e c_e (a_e.F)^2 (linear in chain length)")
import t1_chains as t1
from qm_chains import geom
for n in (4, 8, 16, 32):
    sym, X = geom("alk", n); X = X / 0.529177210903; par = np.array([0.937, 4.038, 0.0, 0.0, 1.0])
    a = t1.alpha(sym, X, par)[0, 0]; b_, edges = t1.setup(sym, X)
    bound = sum({"CC": par[0], "CH": par[1], "HH": par[1]}[ty] * O / t1.OREF[ty] * (X[i, 0] - X[j, 0]) ** 2 for i, j, O, ty in edges)
    print(f"  C{n}: alpha_xx(flow) {a:.2f} <= bound {bound:.2f}; per carbon {a/n:.3f}")
