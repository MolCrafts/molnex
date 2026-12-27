"""Rough relative cost per atom pair (numpy, one thread, 2e5 random pairs): isotropic s-s overlap, s+p+d contraction
(ladder f0..f4 + tensor contraction), and off-centre clouds (m x m s-s evaluations per atom pair)."""
import time
import numpy as np
import kern as K
import kern_gen as G

rng = np.random.default_rng(0)
n = 200000
a, b = rng.uniform(1.8, 3.2, n), rng.uniform(1.8, 3.2, n)
Rv = rng.normal(size=(n, 3)) * 3 + 1.0
N1, N2 = rng.uniform(0.5, 2, n), rng.uniform(0.5, 2, n)
m1, m2 = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
Q1 = rng.normal(size=(n, 3, 3)); Q1 = Q1 + Q1.transpose(0, 2, 1); Q2 = rng.normal(size=(n, 3, 3)); Q2 = Q2 + Q2.transpose(0, 2, 1)


def iso():
    R = np.sqrt((Rv**2).sum(1))
    D = b * b - a * a
    ea, eb = np.exp(-a * R), np.exp(-b * R)
    return N1 * N2 * a**4 * b**4 / (8 * np.pi) * ((ea / a + eb / b) / D**2 + 4 * (eb - ea) / (D**3 * R))


def spd():
    R = np.sqrt((Rv**2).sum(1))
    f0, f1, f2, f3, f4 = G.O_gen(a, b, R)
    a1 = (m1 * Rv).sum(1); b1 = (m2 * Rv).sum(1); ab = (m1 * m2).sum(1)
    Q1R = np.einsum("nkl,nl->nk", Q1, Rv); Q2R = np.einsum("nkl,nl->nk", Q2, Rv)
    q1 = (Q1R * Rv).sum(1); q2 = (Q2R * Rv).sum(1)
    out = N1 * N2 * f0 + (N1 * b1 - N2 * a1) * f1 - (a1 * b1 * f2 + ab * f1) + 0.5 * N1 * q2 * f2 + 0.5 * N2 * q1 * f2
    out += -0.5 * (a1 * q2 * f3 + 2 * (m1 * Q2R).sum(1) * f2) + 0.5 * (b1 * q1 * f3 + 2 * (m2 * Q1R).sum(1) * f2)
    out += 0.25 * (q1 * q2 * f4 + 4 * (Q1R * Q2R).sum(1) * f3 + 2 * (Q1 * Q2).sum((1, 2)) * f2)
    return out


def best(f, k=7):
    t = []
    for _ in range(k):
        t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return min(t)


t_iso, t_spd = best(iso), best(spd)
print(f"isotropic s-s:           {t_iso/n*1e9:7.1f} ns/pair   1.00")
print(f"s+p (ladder to f2):      estimated between the two")
print(f"s+p+d (traceless Q):     {t_spd/n*1e9:7.1f} ns/pair   {t_spd/t_iso:.2f}")
for m in (2, 3):
    print(f"off-centre, {m} clouds/atom: {m*m*t_iso/n*1e9:7.1f} ns/pair   {m*m:.2f}   ({m*m} s-s evaluations)")
print("exponentials per atom pair: iso 2, s+p+d 2, off-centre 2 m^2; square roots: 1, 1, m^2")
