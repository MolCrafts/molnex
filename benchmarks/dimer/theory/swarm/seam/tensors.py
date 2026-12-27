"""Multipole and invisible channels as differential operators on Sonine bumps (Hobson), and their
two-centre energies as derivative tensors of the scalar bump-bump function S(R)."""
import itertools
import math

import numpy as np
from numpy.polynomial import Polynomial as Poly

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sonine import Bump, Pair  # noqa: E402

I3 = np.eye(3)


def radial_tensors(f, R, nmax=4):
    """f[k] = (1/R d/dR)^k F at |R|; returns [d^n F / dR_a.. ] for n = 0..nmax."""
    out = [np.asarray(f[0])]
    if nmax >= 1:
        out.append(R * f[1])
    if nmax >= 2:
        out.append(I3 * f[1] + np.multiply.outer(R, R) * f[2])
    if nmax >= 3:
        dR = np.multiply.outer(I3, R)
        out.append((dR + dR.transpose(0, 2, 1) + dR.transpose(2, 0, 1)) * f[2] + np.multiply.outer(np.multiply.outer(R, R), R) * f[3])
    if nmax >= 4:
        dd = np.multiply.outer(I3, I3)
        s2 = dd + dd.transpose(0, 2, 1, 3) + dd.transpose(0, 3, 1, 2)
        RR = np.multiply.outer(R, R)
        dRR = np.multiply.outer(I3, RR)
        s3 = sum(dRR.transpose(p) for p in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (2, 0, 1, 3), (2, 0, 3, 1), (2, 3, 0, 1)))
        out.append(s2 * f[2] + s3 * f[3] + np.multiply.outer(RR, RR) * f[4])
    return out


def fk_pair(pair, R, nmax=4):
    return pair.fk(R, nmax)


def fk_self(pair):
    return pair.fk0()


def self_tensors(pair):
    f = fk_self(pair)
    dd = np.multiply.outer(I3, I3)
    return [np.asarray(f[0]), np.zeros(3), I3 * f[1], np.zeros((3, 3, 3)), (dd + dd.transpose(0, 2, 1, 3) + dd.transpose(0, 3, 1, 2)) * f[2]]


class Table:
    """Pair objects for a list of bumps, built once ("per element pair" set-up cost)."""

    def __init__(self, bumps):
        self.b = bumps
        self.p = {(i, j): Pair(bumps[i], bumps[j]) for i in range(len(bumps)) for j in range(len(bumps))}
        self.cache = {}

    def D(self, i, j, R):
        r = float(np.linalg.norm(R))
        if r < 1e-12:
            return self_tensors(self.p[i, j])
        return radial_tensors(fk_pair(self.p[i, j], r), np.asarray(R, float))


def energy(table, src_i, src_j, R):
    """Coulomb energy of two source lists; a source (bump, T) is the density T . grad^n g_bump.
    R = R_j - R_i.   E = sum (-1)^{n_b} <T_a x T_b, grad^{n_a+n_b} S_ab(R)>"""
    e = 0.0
    cache = {}
    for ba, Ta in src_i:
        for bb, Tb in src_j:
            if (ba, bb) not in cache:
                cache[ba, bb] = table.D(ba, bb, R)
            na, nb = np.ndim(Ta), np.ndim(Tb)
            e += (-1) ** nb * np.sum(np.multiply.outer(Ta, Tb) * cache[ba, bb][na + nb])
    return e


# ---- reference: brute-force 3D quadrature of  int rho_i(r) Phi_j(r - R) d3r --------------------
def _fk_poly(P, r, nmax, odd_shift=0):
    out = []
    for k in range(nmax + 1):
        out.append(P(r) / r ** ((2 * k + 1) * odd_shift))
        P = Poly([0, 1]) * P.deriv() - (2 * k + 1) * P if odd_shift else Poly(P.deriv().coef[1:]) if len(P.coef) > 1 else Poly([0.0])
    return out


def field_of(bump, T, pts, kind):
    """T . grad^n F(|x|) at points, F = density g (kind 'rho') or potential (kind 'pot')."""
    n = np.ndim(T)
    r = np.linalg.norm(pts, axis=-1)
    val = np.zeros(len(pts))
    inside = r < bump.a
    for mask, P, shift in ((inside, bump.g if kind == "rho" else bump.phi, 0), (~inside, None if kind == "rho" else Poly([1.0]), 1)):
        if P is None or not mask.any():
            continue
        rr = r[mask]
        f = _fk_poly(P, rr, n, shift)
        x = pts[mask]
        if n == 0:
            v = T * f[0]
        elif n == 1:
            v = (x @ T) * f[1]
        elif n == 2:
            v = np.trace(T) * f[1] + np.einsum("pa,ab,pb->p", x, T, x) * f[2]
        val[mask] = v
    return val


def brute(bumps, src_i, src_j, R, nr=160, nt=160, nphi=48):
    a = max(bumps[b].a for b, _ in src_i)
    x, w = np.polynomial.legendre.leggauss(nr)
    r, wr = 0.5 * a * (x + 1), 0.5 * a * w
    c, wc = np.polynomial.legendre.leggauss(nt)
    ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    # polar axis along R so that the kink surface |r - R| = b is resolved by the theta rule
    ez = R / np.linalg.norm(R)
    ex = np.cross(ez, [0.3, -0.5, 0.8])
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    rr, cc, pp = np.meshgrid(r, c, ph, indexing="ij")
    ss = np.sqrt(1 - cc**2)
    pts = (rr * ss * np.cos(pp))[..., None] * ex + (rr * ss * np.sin(pp))[..., None] * ey + (rr * cc)[..., None] * ez
    wts = (wr[:, None, None] * wc[None, :, None] * (2 * np.pi / nphi)) * rr**2
    pts = pts.reshape(-1, 3)
    rho = sum(field_of(bumps[b], T, pts, "rho") for b, T in src_i)
    pot = sum(field_of(bumps[b], T, pts - R, "pot") for b, T in src_j)
    return float((rho * pot * wts.reshape(-1)).sum())


def point_energy(src_i, src_j, R):
    r = float(np.linalg.norm(R))
    D = radial_tensors([(-1) ** k * float(np.prod(np.arange(1, 2 * k, 2))) / r ** (2 * k + 1) for k in range(5)], np.asarray(R, float))
    e = 0.0
    for _, Ta in src_i:
        for _, Tb in src_j:
            na, nb = np.ndim(Ta), np.ndim(Tb)
            e += (-1) ** nb * np.sum(np.multiply.outer(Ta, Tb) * D[na + nb])
    return e


def main():
    rng = np.random.default_rng(0)
    bumps = [Bump(6, 2.4), Bump(7, 1.9), Bump(6, 1.6), Bump(8, 2.1)]
    tab = Table(bumps)

    def traceless():
        A = rng.normal(size=(3, 3))
        A = A + A.T
        return A - np.trace(A) / 3 * I3

    q1, mu1, th1, s1 = 0.7, rng.normal(size=3), traceless(), 0.35
    q2, mu2, th2, s2 = -1.1, rng.normal(size=3), traceless(), -0.5
    # density = [q - mu.grad + (1/2) Theta:grad grad + s lap] g ; the s-term is an invisible mode
    A_vis = [(0, q1), (1, -mu1), (1, 0.5 * th1)]
    B_vis = [(2, q2), (3, -mu2), (3, 0.5 * th2)]
    A_inv = [(0, s1 * I3)]
    B_inv = [(3, s2 * I3)]
    print("== M1 channel-by-channel two-centre energies: derivative-of-S closed form vs 3D quadrature")
    u = np.array([0.36, -0.48, 0.8])
    for name, sa, sb in (("q-q", [(0, q1)], [(2, q2)]), ("q-mu", [(0, q1)], [(3, -mu2)]), ("mu-mu", [(1, -mu1)], [(3, -mu2)]), ("q-Theta", [(0, q1)], [(3, 0.5 * th2)]), ("mu-Theta", [(1, -mu1)], [(3, 0.5 * th2)]), ("Theta-Theta", [(1, 0.5 * th1)], [(3, 0.5 * th2)]), ("q-inv", [(0, q1)], B_inv), ("inv-inv", A_inv, B_inv), ("mu-inv", [(1, -mu1)], B_inv)):
        for R in (1.3, 2.6):
            e = energy(tab, sa, sb, R * u)
            ref = brute(bumps, sa, sb, R * u)
            print(f"  {name:12s} R={R}: closed {e:+.9f}  quadrature {ref:+.9f}  diff {e - ref:+.1e}   point-multipole {point_energy(sa, sb, R * u):+.6f}")
    print("== M2 far-field invariance: beyond a_i + a_j the energy is the point-multipole energy, whatever the invisible part")
    for R in (4.4, 4.6, 6.0):
        full = energy(tab, A_vis + A_inv, B_vis + B_inv, R * u)
        vis = energy(tab, A_vis, B_vis, R * u)
        ref = brute(bumps, A_vis + A_inv, B_vis + B_inv, R * u, nr=120, nt=120, nphi=32)
        print(f"  R={R} (a_i+a_j max = 4.5): full {full:+.12f}  visible-only {vis:+.12f}  point {point_energy(A_vis, B_vis, R * u):+.12f}  quadrature(full) {ref:+.9f}")
    print("== M3 invisible q-s term equals -4 pi q s G(R) (bump overlap), strictly zero beyond a+b")
    pr = tab.p[0, 3]
    for R in (1.0, 3.0, 4.6):
        print(f"  R={R}: {energy(tab, [(0, q1)], [(3, s2 * I3)], R * u):+.10f}   -4 pi q s G = {-4 * math.pi * q1 * s2 * pr.G(R) if R < pr.hi else 0.0:+.10f}")
    print("== M4 energy and force continuity at the breakpoints (full multipole set, incl. quadrupole-quadrupole)")
    for Rb in (tab.p[1, 3].hi, tab.p[1, 3].lo):
        for k, lab in ((0, "E"), (1, "dE/dR"), (2, "d2E/dR2")):
            h = 1e-3
            f = lambda R: energy(tab, [(1, 0.5 * th1)], [(3, 0.5 * th2)], R * u)
            if k == 0:
                l, r_ = f(Rb - 1e-9), f(Rb + 1e-9)
            elif k == 1:
                l, r_ = (f(Rb - 1e-9) - f(Rb - 1e-9 - h)) / h, (f(Rb + 1e-9 + h) - f(Rb + 1e-9)) / h
            else:
                l, r_ = (f(Rb - 1e-9) - 2 * f(Rb - h) + f(Rb - 2 * h)) / h**2, (f(Rb + 1e-9) - 2 * f(Rb + h) + f(Rb + 2 * h)) / h**2
            print(f"  Theta-Theta at R={Rb:.2f}: {lab} left {l:+.6e} right {r_:+.6e}")


if __name__ == "__main__":
    main()
