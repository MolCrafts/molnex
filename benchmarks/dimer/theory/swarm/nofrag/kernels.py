"""Closed-form two-centre kernels of normalised Slater clouds g_b(r) = b^3/(8 pi) exp(-b r)  (atomic units).
T(R;a,b): Coulomb energy of two unit clouds; V(R;b): potential of a unit cloud at a point; O(R;a,b): overlap.
All are g(R)/R with g = 1 - sum_k P_k(R) exp(-gamma_k R); derivatives follow from g, g', g''.
O = -(1/4 pi) laplacian T = -g''/(4 pi R).   Valid for R > 0 (used at R >= 1.5 bohr); on-site values separate.
"""
import numpy as np

def _terms(a, b):
    if abs(a - b) < 1e-9 * (a + b):
        return [(np.poly1d([a**3 / 48, 3 * a**2 / 16, 11 * a / 16, 1.0]), a)]
    d = a * a - b * b
    A = np.poly1d([b**4 * a / 2 / d**2, b**4 * (1 + 2 * a * a / d) / d**2])
    B = np.poly1d([a**4 * b / 2 / d**2, a**4 * (1 - 2 * b * b / d) / d**2])
    return [(A, a), (B, b)]

def _g(R, terms):
    g = np.ones_like(R); g1 = np.zeros_like(R); g2 = np.zeros_like(R)
    for P, c in terms:
        e = np.exp(-c * R); P1 = P.deriv(); P2 = P1.deriv()
        g -= P(R) * e
        g1 -= (P1(R) - c * P(R)) * e
        g2 -= (P2(R) - 2 * c * P1(R) + c * c * P(R)) * e
    return g, g1, g2

def _k(R, terms):
    """returns K, K', K'', and -g''/(4 pi R)"""
    R = np.asarray(R, float); g, g1, g2 = _g(R, terms)
    return g / R, g1 / R - g / R**2, g2 / R - 2 * g1 / R**2 + 2 * g / R**3, -g2 / (4 * np.pi * R)

def T(R, a, b): return _k(R, _terms(a, b))          # T, T', T'', O
def V(R, b): return _k(R, [(np.poly1d([b / 2, 1.0]), b)])  # V, V', V'', cloud density at R
def T0(a, b): return a * b * (a * a + 3 * a * b + b * b) / (2 * (a + b) ** 3)
def O0(a, b): return a**3 * b**3 / (8 * np.pi * (a + b) ** 3)

if __name__ == "__main__":
    # quadrature check: T = int g_a(r) V(|r - R|; b) d3r ; O = int g_a g_b
    x, w = np.polynomial.legendre.leggauss(200)
    def quad(a, b, R):
        r = (x + 1) * 20; wr = w * 20; c = x; wc = w
        rr, cc = np.meshgrid(r, c, indexing="ij")
        d = np.sqrt(rr**2 + R**2 - 2 * rr * R * cc).clip(1e-9)
        ga = a**3 / (8 * np.pi) * np.exp(-a * rr); gb = b**3 / (8 * np.pi) * np.exp(-b * d)
        Vb = (1 - np.exp(-b * d) * (1 + b * d / 2)) / d
        W = 2 * np.pi * rr**2 * wr[:, None] * wc[None]
        return (ga * Vb * W).sum(), (ga * gb * W).sum()
    for a, b, R in [(1.9, 1.9, 2.5), (1.92, 2.94, 2.06), (2.62, 1.92, 3.0), (2.62, 2.94, 4.0)]:
        q = quad(a, b, R); k = T(R, a, b)
        h = 1e-4; fd1 = (T(R + h, a, b)[0] - T(R - h, a, b)[0]) / (2 * h); fd2 = (T(R + h, a, b)[0] - 2 * k[0] + T(R - h, a, b)[0]) / h**2
        print(f"a={a} b={b} R={R}: T {k[0]:.8f} quad {q[0]:.8f} | O {k[3]:.3e} quad {q[1]:.3e} | T' {k[1]:.6f} fd {fd1:.6f} | T'' {k[2]:.6f} fd {fd2:.6f}")
    print("T->T0:", T(1e-3, 1.9, 2.6)[0], T0(1.9, 2.6), T(1e-3, 2., 2.)[0], T0(2., 2.), " O->O0", T(1e-2, 1.9, 2.6)[3], O0(1.9, 2.6))
