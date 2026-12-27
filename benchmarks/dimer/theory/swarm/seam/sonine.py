"""Compact "Sonine bump" family for the short/long-range seam. Pure numpy/scipy, no model code.

Generator (unit charge, radius a, smoothness index N):
    g_N(r) = c_N (1 - r^2/a^2)^N  (r < a),  c_N = Gamma(N+5/2) / (pi^1.5 a^3 N!)
Form factor (Sonine's first finite integral):  g~(k) = Lam_{N+1}(ka),  Lam_v(x) = (2v+1)!! j_v(x)/x^v.
All multipole/invisible channels of an atom are differential operators on g (Hobson):
    Y_lm(grad) g_N  ~  r^l Y_lm (1-r^2/a^2)^(N-l),      lap g_N = zero-multipole (invisible) mode.
Two-centre Coulomb energy of two unit bumps: S_AB(R) = P(R)/R, piecewise polynomial with breakpoints
|a-b| and a+b, equal to 1/R beyond a+b.  lap S = -4 pi G,  G = g_A * g_B (overlap, compact).
"""
import math
from fractions import Fraction

import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy import integrate, special


class Bump:
    def __init__(self, N, a):
        self.N, self.a = N, a
        c = math.gamma(N + 2.5) / (math.pi**1.5 * a**3 * math.factorial(N))
        self.g = c * Poly([1, 0, -1 / a**2]) ** N
        gs2 = self.g * Poly([0, 0, 1])
        q = 4 * math.pi * gs2.integ()  # enclosed charge, starts at r^3
        gs = (self.g * Poly([0, 1])).integ()
        h = 4 * math.pi * (gs(a) - gs)
        self.phi = Poly(q.coef[1:]) + h  # potential inside, even polynomial
        self.Psi = (self.phi * Poly([0, 1])).integ()  # int_0^s t phi(t) dt, inside
        self.c_out = self.Psi(a) - a

    def rho(self, r):
        return np.where(r < self.a, self.g(np.minimum(r, self.a)), 0.0)

    def pot(self, r):
        return np.where(r < self.a, self.phi(np.minimum(r, self.a)), 1 / np.maximum(r, 1e-300))

    def chi(self, r):  # invisible potential: pot - 1/r, compact
        return self.pot(r) - 1 / r

    def dchi(self, r):
        return np.where(r < self.a, self.phi.deriv()(np.minimum(r, self.a)) + 1 / r**2, 0.0)

    def PsiAll(self, s):
        return np.where(s <= self.a, self.Psi(np.minimum(s, self.a)), s + self.c_out)

    def r2(self):  # <r^2>
        return 4 * math.pi * (self.g * Poly([0, 0, 0, 0, 1])).integ()(self.a)


_GL = np.polynomial.legendre.leggauss(40)


def S_exact(A, B, R):
    """Coulomb energy of two unit bumps at distance R: exact (Gauss-Legendre on polynomial pieces)."""
    a, b = A.a, B.a
    pts = sorted({0.0, a} | {p for p in (b - R, R - b, R + b, R) if 0 < p < a})
    tot = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        r = 0.5 * (hi - lo) * _GL[0] + 0.5 * (hi + lo)
        f = r * A.g(r) * (B.PsiAll(R + r) - B.PsiAll(np.abs(R - r)))
        tot += 0.5 * (hi - lo) * (_GL[1] * f).sum()
    return 2 * math.pi * tot / R


# ---- exact rational polynomial algebra (lists of Fractions, lowest power first) -----------------
def _add(p, q):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]


def _mul(p, q):
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if x:
            for j, y in enumerate(q):
                out[i + j] += x * y
    return out


def _scale(p, c):
    return [c * x for x in p]


def _pow(p, n):
    out = [Fraction(1)]
    for _ in range(n):
        out = _mul(out, p)
    return out


def _deriv(p):
    return [k * p[k] for k in range(1, len(p))] or [Fraction(0)]


def _val(p, x):
    out = Fraction(0)
    for c in reversed(p):
        out = out * x + c
    return out


def _exact_bump(N, a):
    """pi*g (coefficients in r) and Psi(s) = int_0^s t phi(t) dt inside, and c = Psi(a) - a; all rational."""
    a = Fraction(str(a))
    chat = Fraction(math.prod(range(1, 2 * N + 4, 2)), 2 ** (N + 2) * math.factorial(N)) / a**3
    g = _scale(_pow([Fraction(1), Fraction(0), -1 / a**2], N), chat)
    q = [Fraction(0)] * 3 + [4 * g[m] / (m + 3) for m in range(len(g))]  # enclosed charge
    gs = [Fraction(0)] * 2 + [g[m] / (m + 2) for m in range(len(g))]  # int_0^r g s ds
    phi = _add(q[1:], _add([4 * _val(gs, a)], _scale(gs, Fraction(-4))))
    Psi = [Fraction(0)] * 2 + [phi[m] / (m + 2) for m in range(len(phi))]
    return a, g, Psi, _val(Psi, a) - a


class Pair:
    """Closed form of the bump-bump Coulomb energy: S(R) = P(R)/R, P an exact rational polynomial.

    region I   R <= |a-b| (small ball s inside big ball B):
        P = 2 int_0^{a_s} r ghat_s(r) [Psi_B(R+r) - Psi_B(R-r)] dr                 (odd polynomial)
    region II  |a-b| <= R <= a+b:
        P = 2 { int_0^{R-b} 2 r^2 ghat_A dr + int_{R-b}^{a} r ghat_A(r) [R + r + c_B - Psi_B(R-r)] dr }
    region III R >= a+b:  P = 1.                      ghat = pi g,  Psi_B(s) = int_0^s t phi_B(t) dt.
    """

    def __init__(self, A, B):
        self.A, self.B = A, B
        a, gA, PsiA, cA = _exact_bump(A.N, A.a)
        b, gB, PsiB, cB = _exact_bump(B.N, B.a)
        self.lo, self.hi = float(abs(a - b)), float(a + b)
        self.xlo, self.xhi = abs(a - b), a + b
        # region II
        Rb = [-b, Fraction(1)]
        P = [Fraction(0)]
        for m, gm in enumerate(gA):
            if not gm:
                continue
            P = _add(P, _scale(_pow(Rb, m + 3), 2 * gm / (m + 3)))
            # integrand r^{m+1} * sum_p coef_p(R) r^p
            coefs = {0: [cB, Fraction(1)], 1: [Fraction(1)]}
            for n, psi in enumerate(PsiB):
                if not psi:
                    continue
                for k in range(n + 1):
                    term = [Fraction(0)] * (n - k) + [-psi * math.comb(n, k) * (-1) ** k]
                    coefs[k] = _add(coefs.get(k, [Fraction(0)]), term)
            for p, cp in coefs.items():
                e = m + 1 + p + 1
                lim = _add([a**e], _scale(_pow(Rb, e), Fraction(-1)))
                P = _add(P, _scale(_mul(cp, lim), gm / e))
        self.PII = _scale(P, Fraction(2))
        # region I: small ball inside the big one
        (s, gs, _, _), (_, _, PsiBig, _) = ((a, gA, PsiA, cA), (b, gB, PsiB, cB)) if a <= b else ((b, gB, PsiB, cB), (a, gA, PsiA, cA))
        P = [Fraction(0)]
        for m, gm in enumerate(gs):
            if not gm:
                continue
            for n, psi in enumerate(PsiBig):
                if not psi:
                    continue
                for k in range(1, n + 1, 2):
                    e = m + k + 2
                    P = _add(P, [Fraction(0)] * (n - k) + [2 * gm * psi * math.comb(n, k) * s**e / e])
        self.PI = _scale(P, Fraction(2))
        self._f = {}

    def _fk_polys(self, region, nmax):
        """f_k = (1/R d/dR)^k S = P_k / R^(2k+1),  P_{k+1} = R P_k' - (2k+1) P_k.  Returns (power, float coefs)."""
        key = (region, nmax)
        if key not in self._f:
            P = {1: self.PI, 2: self.PII, 3: [Fraction(1)]}[region]
            out = []
            for k in range(nmax + 1):
                low = next((i for i, c in enumerate(P) if c), 0)
                out.append((low - 2 * k - 1, np.array([float(c) for c in P[low:]][::-1])))
                P = _add([Fraction(0)] + _deriv(P), _scale(P, Fraction(-(2 * k + 1))))
            self._f[key] = out
        return self._f[key]

    def region(self, R):
        return 3 if R >= self.hi else (1 if R < self.lo else 2)

    def fk(self, R, nmax=4):
        return [R**p * np.polyval(c, R) for p, c in self._fk_polys(self.region(R), nmax)]

    def fk0(self):
        """R -> 0 limits of f_0, f_1, f_2 (on-site Coulomb integrals)."""
        out = []
        for p, c in self._fk_polys(1 if self.lo > 0 else 2, 2):
            assert p >= 0, "on-site limit exists"
            out.append(c[-1] if p == 0 else 0.0)
        return out

    def derivs(self, R, n=4):
        """S and its first n radial derivatives at scalar R."""
        P = {1: self.PI, 2: self.PII, 3: [Fraction(1)]}[self.region(R)]
        d = []
        for k in range(n + 1):
            d.append(float(sum(float(c) * R**i for i, c in enumerate(P))))
            P = _deriv(P)
        out = []
        for k in range(n + 1):
            out.append((d[k] - (k * out[k - 1] if k else 0)) / R)
        return out

    def G(self, R):  # overlap g_A * g_B = -lap S / 4 pi
        d = self.derivs(R, 2)
        return -(d[2] + 2 * d[1] / R) / (4 * math.pi)

    def contact_order(self):
        """Exact multiplicity of the zero of (P_II - 1) at a+b and of (P_II - P_I) at |a-b|:
        S is C^(order-1) there."""
        res = []
        for x, P in ((self.xhi, _add(self.PII, [Fraction(-1)])), (self.xlo, _add(self.PII, _scale(self.PI, Fraction(-1))))):
            k = 0
            while k < 60 and _val(P, x) == 0:
                P = _deriv(P)
                k += 1
            res.append(k)
        return res


def brute_S(fa, pb, a, R, n=400):
    """int rho_A(r) phi_B(|r - R|) d3r by 2D quadrature (reference)."""
    x, w = np.polynomial.legendre.leggauss(n)
    r = 0.5 * a * (x + 1)
    wr = 0.5 * a * w
    rr, cc = np.meshgrid(r, x, indexing="ij")
    d = np.sqrt(rr**2 + R**2 - 2 * rr * R * cc)
    return 2 * math.pi * ((fa(rr) * pb(d) * rr**2) * wr[:, None] * w[None]).sum()


def Lam(v, x):
    return special.factorial2(2 * v + 1) * special.spherical_jn(v, x) / x**v


def W_prolate(dchiA, dchiB, R, n=300, xi_max=None):
    """(1/4pi) int grad chi_A . grad chi_B in prolate spheroidal coordinates (Jacobian kills both 1/r^2)."""
    x, w = np.polynomial.legendre.leggauss(n)
    eta, weta = x, w
    # xi in [1, xi_max], graded
    tot = 0.0
    edges = 1 + (xi_max - 1) * np.linspace(0, 1, 9) ** 2
    for lo, hi in zip(edges[:-1], edges[1:]):
        xi = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        wxi = 0.5 * (hi - lo) * w
        X, E = np.meshgrid(xi, eta, indexing="ij")
        ra, rb = 0.5 * R * (X + E), 0.5 * R * (X - E)
        cosang = (ra**2 + rb**2 - R**2) / (2 * ra * rb)  # angle between r_A and r_B unit vectors
        f = dchiA(ra) * dchiB(rb) * cosang * (R / 2) ** 3 * (X**2 - E**2)
        tot += 2 * math.pi * (f * wxi[:, None] * weta[None]).sum()
    return tot / (4 * math.pi)


def main():
    print("== T1 generator: normalisation, exterior potential, uniform-ball limit")
    for N, a in ((0, 1.3), (2, 2.0), (4, 2.7)):
        A = Bump(N, a)
        q = integrate.quad(lambda r: 4 * math.pi * r * r * A.g(r), 0, a)[0]
        print(f"  N={N} a={a}: charge {q:.12f}  phi(a)-1/a {A.phi(a) - 1 / a:+.2e}  phi'(a)+1/a^2 {A.phi.deriv()(a) + 1 / a**2:+.2e}")
    A = Bump(0, 1.0)
    for R in (0.3, 1.1, 1.9):
        ref = 6 / 5 - R**2 / 2 + 3 * R**3 / 16 - R**5 / 160
        print(f"  two uniform balls a=b=1, R={R}: S {S_exact(A, A, R):.12f}  textbook {ref:.12f}")

    print("== T2 two-centre S(R): piecewise polynomial vs 2D quadrature vs k-space (Sonine form factor)")
    A, B = Bump(3, 2.2), Bump(4, 1.5)
    pr = Pair(A, B)
    for R in (0.2, 0.69, 0.71, 1.5, 2.9, 3.69, 3.71, 5.0):
        s = pr.derivs(R, 0)[0]
        ref = brute_S(A.rho, B.pot, A.a, R)
        ks = integrate.quad(lambda k: 2 / math.pi * Lam(A.N + 1, k * A.a) * Lam(B.N + 1, k * B.a) * np.sinc(k * R / math.pi), 1e-9, 40, limit=200)[0]
        print(f"  R={R:5.2f}  closed {s:.12f}  quad2D {ref:.12f}  kspace {ks:.10f}  1/R {1 / R:.12f}")
    worst = max(abs(pr.derivs(R, 0)[0] - S_exact(A, B, R)) for R in np.linspace(0.01, 3.69, 400))
    print(f"  max |closed form - Gauss-Legendre| on a dense grid: {worst:.2e}  (degree {len(pr.PII) - 1})")

    print("== T3 smoothness (exact rational arithmetic): S is C^(k-1) at a breakpoint, k = order of first jump")
    for NA, NB in ((0, 0), (1, 1), (2, 2), (3, 4), (2, 5)):
        k_hi, k_lo = Pair(Bump(NA, 2.2), Bump(NB, 1.5)).contact_order()
        print(f"  N=({NA},{NB}): first discontinuous derivative at a+b: {k_hi}; at |a-b|: {k_lo}   (N_A+N_B+4 = {NA + NB + 4})")

    print("== T4 invisible-mode identity  E = 1/R + chi_A(R) + chi_B(R) + (1/4pi) int grad chi_A . grad chi_B")
    R = 1.7
    # Slater 1s densities  rho = al^3/(8 pi) exp(-al r):  chi = -exp(-al r)(1/r + al/2)
    def sl(al):
        return (lambda r: -np.exp(-al * r) * (1 / r + al / 2)), (lambda r: np.exp(-al * r) * (1 / r**2 + al / r + al * al / 2)), (lambda r: al**3 / (8 * math.pi) * np.exp(-al * r))
    cA, dA, rA = sl(1.8)
    cB, dB, rB = sl(2.6)
    Eex = brute_S_inf(rA, lambda r: 1 / r + cB(r), R)
    W = W_prolate(dA, dB, R, xi_max=1 + 60 / R)
    print(f"  Slater(1.8)-Slater(2.6): exact {Eex:.10f}  identity {1 / R + cA(R) + cB(R) + W:.10f}   [pt-pt {1 / R:.6f}, pt-chi {cA(R) + cB(R):+.6f}, chi-chi {W:+.6f}]")
    # Gaussians rho = (al/pi)^1.5 exp(-al r^2): chi = -erfc(sqrt(al) r)/r
    def ga(al):
        s = math.sqrt(al)
        return (lambda r: -special.erfc(s * r) / r), (lambda r: special.erfc(s * r) / r**2 + 2 * s / math.sqrt(math.pi) * np.exp(-al * r * r) / r)
    cA, dA = ga(0.9)
    cB, dB = ga(1.7)
    Eex = special.erf(math.sqrt(0.9 * 1.7 / (0.9 + 1.7)) * R) / R
    W = W_prolate(dA, dB, R, xi_max=1 + 16 / R)
    print(f"  Gauss(0.9)-Gauss(1.7):   exact {Eex:.10f}  identity {1 / R + cA(R) + cB(R) + W:.10f}   [chi-chi {W:+.6f}]")
    A, B = Bump(3, 2.2), Bump(4, 1.5)
    pr = Pair(A, B)
    for R in (0.5, 1.7, 3.0):
        W = W_prolate(A.dchi, B.dchi, R, n=600, xi_max=1 + 2 * (A.a + B.a) / R)
        print(f"  Sonine(3,2.2)-(4,1.5) R={R}: closed {pr.derivs(R, 0)[0]:.8f}  identity {1 / R + float(A.chi(R)) + float(B.chi(R)) + W:.8f}   [pt-chi {float(A.chi(R) + B.chi(R)):+.5f}, chi-chi {W:+.5f}]")

    print("== T5 exact rational closed form, equal radii a=b=1 (x = R/a):  R*S = sum c_k x^k on [0, 2]")
    for N in (2, 3):
        A = Bump(N, 1.0)
        pr = Pair(A, A)
        print(f"  N={N}: R*S = " + " + ".join(f"({f})x^{k}" for k, f in enumerate(pr.PII) if f != 0))
        print(f"     check at x=1.3: closed {pr.derivs(1.3, 0)[0]:.13f}  Gauss-Legendre {S_exact(A, A, 1.3):.13f};  S(0) = {pr.fk0()[0]:.10f}/a (on-site Coulomb, 'hardness')")


def brute_S_inf(fa, pb, R, n=400, rmax=30.0):
    x, w = np.polynomial.legendre.leggauss(n)
    tot = 0.0
    edges = rmax * np.linspace(0, 1, 7) ** 2
    for lo, hi in zip(edges[:-1], edges[1:]):
        r = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        wr = 0.5 * (hi - lo) * w
        # split the angle at the cusp of phi_B (r = R, cos = 1) by a substitution d = |r - R|
        dmin, dmax = np.abs(r - R), r + R
        d = 0.5 * (dmax - dmin)[:, None] * x[None] + 0.5 * (dmax + dmin)[:, None]
        wd = 0.5 * (dmax - dmin)[:, None] * w[None]
        # int dcos f(d) = int d dd / (r R) f(d)
        tot += 2 * math.pi * ((fa(r) * r**2 * wr)[:, None] * pb(d) * d / (r[:, None] * R) * wd).sum()
    return tot


if __name__ == "__main__":
    main()
