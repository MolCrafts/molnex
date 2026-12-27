"""Check every closed form against numerical quadrature. Run with the qm python (needs pyscf for Becke grids)."""
import numpy as np
from scipy import integrate
from pyscf import gto, dft
import kern as K

rng = np.random.default_rng(0)
P = print


def fourier(a, b, R, coul):
    f = lambda k: (a * a / (k * k + a * a)) ** 2 * (b * b / (k * k + b * b)) ** 2 * (np.sinc(k * R / np.pi)) * ((2 / np.pi) if coul else k * k / (2 * np.pi**2))
    return integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-14, epsrel=1e-12)[0]


P("1. radial kernels vs 1D Fourier quadrature  (a, b, R, O closed, rel err, T closed, rel err)")
worst = 0
for a, b, R in [(2.0, 3.1, 0.7), (1.8, 2.6, 3.0), (2.5, 2.5, 2.0), (2.5, 2.501, 2.0), (2.5, 2.51, 4.0), (3.2, 1.7, 5.5), (2.0, 2.02, 1.0)]:
    o = K.O_ladder(a, b, R)[0]; t = K.T_ladder(a, b, R)[0]
    eo = abs(o / fourier(a, b, R, False) - 1); et = abs(t / fourier(a, b, R, True) - 1)
    worst = max(worst, eo, et)
    P(f"   {a:5.3f} {b:5.3f} {R:4.1f}  {float(o):.10e} {eo:.1e}   {float(t):.10e} {et:.1e}")
P(f"   worst rel err {worst:.1e}")

P("2. ladders f_n = ((1/R) d/dR)^n F vs 8th-order finite differences (worst rel err over cases, n=1..4)")


def fd(fun, R, h=2e-3):
    c = np.array([1 / 280, -4 / 105, 1 / 5, -4 / 5, 0, 4 / 5, -1 / 5, 4 / 105, -1 / 280])
    return sum(ci * fun(R + (i - 4) * h) for i, ci in enumerate(c)) / h


for nm, lad in (("O", K.O_ladder), ("T", K.T_ladder)):
    w = np.zeros(4)
    for a, b, R in [(2.0, 3.1, 0.9), (1.8, 2.6, 3.0), (2.5, 2.5, 2.0), (2.5, 2.503, 2.0), (3.2, 1.7, 5.5)]:
        for n in range(1, 5):
            num = fd(lambda r: lad(a, b, r)[n - 1], R) / R
            w[n - 1] = max(w[n - 1], abs(lad(a, b, R)[n] / num - 1))
    P(f"   {nm}: {w}")
w = np.zeros(4)
for a, R in [(2.0, 0.9), (2.6, 3.0), (1.7, 5.5)]:
    for n in range(1, 5):
        w[n - 1] = max(w[n - 1], abs(K.V_ladder(a, R)[n] / (fd(lambda r: K.V_ladder(a, r)[n - 1], R) / R) - 1))
P(f"   V: {w}")
P("   near-degenerate switch (a-b)/(a+b) = 2.4e-3 vs 2.6e-3: rel jump of f0..f4 of O:",
  [float(abs(K.O_ladder(2.5 * (1 + 2.4e-3), 2.5 * (1 - 2.4e-3), 2.0)[n] / K.O_ladder(2.5 * (1 + 2.6e-3), 2.5 * (1 - 2.6e-3), 2.0)[n] - 1)) for n in range(5)])


def rand_comp(pos, b, lmax):
    Q = rng.normal(size=(3, 3)) * 0.3; Q = Q + Q.T
    return dict(pos=np.array([pos], float), b=np.array([b]), N=np.array([rng.uniform(0.5, 2)]),
                mu=rng.normal(size=(1, 3)) * 0.4 * (lmax >= 1), Q=Q[None] * (lmax >= 2))


def grid2(PA, PB, level=9):
    mol = gto.M(atom=[("H", PA), ("H", PB)], unit="Bohr", basis="sto-3g", verbose=0)
    g = dft.gen_grid.Grids(mol); g.level = level; g.prune = None; g.build()
    return g.coords, g.weights


P("3. multipolar contraction vs 3D Becke quadrature (two-centre grid, level 9)")
P("   lmaxA lmaxB   a     b     R     overlap closed   quad rel err    Coulomb closed   quad rel err")
worst = 0
for la, lb, a, b, Rv in [(0, 0, 2.0, 3.0, [0, 0, 2.5]), (1, 0, 2.2, 2.9, [1.0, 0.5, 2.0]), (1, 1, 2.4, 1.9, [1.5, -0.7, 2.2]),
                         (2, 0, 2.0, 2.7, [0.3, 2.0, 1.5]), (2, 1, 2.6, 2.1, [2.0, 1.0, -1.0]), (2, 2, 2.3, 2.9, [1.2, -1.5, 1.8]),
                         (2, 2, 2.5, 2.5, [0.5, 0.5, 3.0]), (2, 2, 2.0, 3.3, [0.0, 0.0, 4.5])]:
    A = rand_comp([0, 0, 0], a, la); B = rand_comp(Rv, b, lb)
    pts, w = grid2(A["pos"][0], B["pos"][0])
    rA, rB = K.density(A, pts), K.density(B, pts)
    o_q = (rA * rB * w).sum(); o_c = K.overlap(A, B).sum()
    t_q = (rA * K.potential(B, pts) * w).sum()
    Rr = B["pos"][None] - A["pos"][:, None]
    t_c = K.contract(K.T_ladder(A["b"][:, None], B["b"][None], np.linalg.norm(Rr, axis=-1)), Rr, A["N"], A["mu"], A["Q"], B["N"], B["mu"], B["Q"]).sum()
    worst = max(worst, abs(o_q / o_c - 1), abs(t_q / t_c - 1))
    P(f"   {la} {lb}  {a:.1f} {b:.1f} {np.linalg.norm(Rv):5.2f}  {o_c: .10e} {abs(o_q/o_c-1):.1e}   {t_c: .10e} {abs(t_q/t_c-1):.1e}")
P(f"   worst rel err {worst:.1e}")

P("4. potential of a multipolar Slater cloud: Poisson check  -lap(phi)/(4 pi) = rho  by finite differences (rel err)")
A = rand_comp([0, 0, 0], 2.3, 2)
pt = np.array([[0.7, -0.4, 0.9]]); h = 1e-3
lap = sum((K.potential(A, pt + h * e) + K.potential(A, pt - h * e) - 2 * K.potential(A, pt)) / h**2 for e in np.eye(3))
P("  ", float(abs(-lap[0] / (4 * np.pi) / K.density(A, pt)[0] - 1)))
P("5. norms: int g = 1, int O d3R = 1 (radial quadrature):",
  integrate.quad(lambda r: 4 * np.pi * r * r * K.O_ladder(2.0, 3.1, r)[0], 0, 60)[0])
