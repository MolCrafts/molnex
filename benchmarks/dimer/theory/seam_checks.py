"""Identity checks of ``seam.py`` on CPU, float64, random (untrained) parameters. No training.

Run from ``benchmarks/dimer`` with the environment of ``gpu/env.sh``::

    $PY theory/seam_checks.py

Prints one PASS/FAIL line per check with the measured number and its
tolerance, and INFO lines for numbers that have no tolerance.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mpmath as mp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import SYSTEMS, Framer, load  # noqa: E402
from models import build  # noqa: E402
from seam import (  # noqa: E402
    BOHR,
    HARTREE,
    SlaterField,
    slater_onsite,
    slater_pair,
    slater_pair_derivatives,
    slater_pair_screening,
    slater_potential,
    slater_potential_derivatives,
    slater_potential_screening,
)

from molix.compile import Compiler  # noqa: E402

torch.manual_seed(0)
F64 = torch.float64
FAILED = []


def report(name: str, value: float, tol: float) -> None:
    ok = math.isfinite(value) and value <= tol
    if not ok:
        FAILED.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.3e} (tol {tol:.0e})", flush=True)


def info(name: str, text: str) -> None:
    print(f"INFO  {name}: {text}", flush=True)


# ------------------------------------------------------------------ kernels vs quadrature
mp.mp.dps = 30


def ghat(a, k):  # Fourier transform of the unit Slater cloud
    return a**4 / (a * a + k * k) ** 2


def coulomb_ref(a, b, R):
    return 2 / mp.pi * mp.quadosc(lambda k: mp.sin(k * R) / (k * R) * ghat(a, k) * ghat(b, k), [0, mp.inf], omega=R)


def overlap_ref(a, b, R):
    return mp.quadosc(lambda k: k * k * mp.sin(k * R) / (k * R) * ghat(a, k) * ghat(b, k), [0, mp.inf], omega=R) / (2 * mp.pi**2)


def cloud(a, r):
    return a**3 / (8 * mp.pi) * mp.exp(-a * r)


def potential_ref(b, R):  # radial Poisson quadrature, real space
    inner = mp.quad(lambda r: 4 * mp.pi * r * r * cloud(b, r), [0, R]) / R
    return inner + mp.quad(lambda r: 4 * mp.pi * r * cloud(b, r), [R, mp.inf])


PAIRS = [(2.0, 2.0), (2.0, 2.0 + 1e-9), (2.0, 2.0001), (2.0, 2.01), (2.0, 2.5), (1.9, 3.2), (1.0, 6.0), (0.8, 6.0)]
RADII = [0.2 / BOHR, 1.0, 2.0, 3.5, 6.0, 10.0]
errT = errO = errT32 = errO32 = 0.0
worst = ""
for a, b in PAIRS:
    for R in RADII:
        tr, orf = coulomb_ref(mp.mpf(a), mp.mpf(b), mp.mpf(R)), overlap_ref(mp.mpf(a), mp.mpf(b), mp.mpf(R))
        for dt in (F64, torch.float32):
            T, O = slater_pair(torch.tensor(a, dtype=dt), torch.tensor(b, dtype=dt), torch.tensor(R, dtype=dt))
            eT, eO = abs(float(T) / float(tr) - 1), abs(float(O) / float(orf) - 1)
            if dt == F64:
                if max(eT, eO) > max(errT, errO):
                    worst = f"a={a} b={b} R={R:.3f}"
                errT, errO = max(errT, eT), max(errO, eO)
            else:
                errT32, errO32 = max(errT32, eT), max(errO32, eO)
report("Slater Coulomb T vs Fourier quadrature, max rel err (48 points, a=b, a~b, R from 0.2 A)", errT, 1e-11)
report("Slater overlap O vs Fourier quadrature, max rel err (same points)", errO, 1e-11)
info("worst float64 point", worst)
info("same points in float32, max rel err", f"T {errT32:.2e}, O {errO32:.2e}")

# symmetric in the exponents, and continuous through a = b
a = torch.tensor([2.0, 1.3, 4.0], dtype=F64)
b = torch.tensor([2.5, 3.1, 0.9], dtype=F64)
R = torch.tensor([1.1, 2.3, 4.0], dtype=F64)
T1, O1 = slater_pair(a, b, R)
T2, O2 = slater_pair(b, a, R)
report("T, O symmetric under a <-> b, max rel", max(((T1 - T2) / T1).abs().max().item(), ((O1 - O2) / O1).abs().max().item()), 1e-13)

# real-space check of one point: T = int rho_a(r) V_b(|r - R|) d^3r (independent of the Fourier form)
av, bv, Rv = mp.mpf("1.9"), mp.mpf("3.2"), mp.mpf("2.0")
mp.mp.dps = 15


def vb(d):
    return (1 - mp.exp(-bv * d) * (1 + bv * d / 2)) / d


real = mp.quad(lambda r: 2 * mp.pi * r * r * cloud(av, r) * mp.quad(lambda c: vb(mp.sqrt(r * r + Rv * Rv - 2 * r * Rv * c)), [-1, 1]), [0, Rv, 4 * Rv, 40])
T, _ = slater_pair(torch.tensor(1.9, dtype=F64), torch.tensor(3.2, dtype=F64), torch.tensor(2.0, dtype=F64))
report("T vs real-space 2D quadrature (a=1.9, b=3.2, R=2), rel err", abs(float(T) / float(real) - 1), 1e-7)
mp.mp.dps = 30

# potential of a cloud and its derivative
err = errd = 0.0
for bq in (0.8, 2.0, 6.0):
    for R in RADII:
        V, dV = slater_potential(torch.tensor(bq, dtype=F64), torch.tensor(R, dtype=F64))
        ref = potential_ref(mp.mpf(bq), mp.mpf(R))
        dref = mp.diff(lambda t: (1 - mp.exp(-bq * t) * (1 + bq * t / 2)) / t, mp.mpf(R))
        err, errd = max(err, abs(float(V) / float(ref) - 1)), max(errd, abs(float(dV) / float(dref) - 1))
report("cloud potential V vs radial Poisson quadrature, max rel err", err, 1e-12)
report("dV/dR vs numerical derivative, max rel err", errd, 1e-10)

# on-site: T(0; a, b) = int rho_a V_b, and the self-energy coefficient 5/16 (so 1/2 N^2 T0 = 5 b N^2 / 32)
err = 0.0
for a_, b_ in ((2.0, 2.0), (1.9, 3.2), (0.8, 6.0)):
    ref = mp.quad(lambda r: 4 * mp.pi * r * r * cloud(mp.mpf(a_), r) * (1 - mp.exp(-b_ * r) * (1 + b_ * r / 2)) / r, [0, 1, 10, mp.inf])
    err = max(err, abs(float(slater_onsite(torch.tensor(a_, dtype=F64), torch.tensor(b_, dtype=F64))) / float(ref) - 1))
report("on-site T(0;a,b) vs quadrature, max rel err", err, 1e-12)
ref = mp.quad(lambda r: 4 * mp.pi * r * r * cloud(mp.mpf(2), r) * (1 - mp.exp(-2 * r) * (1 + r)) / r, [0, 1, 10, mp.inf])
report("self-energy coefficient: quadrature int rho V / b vs 5/16", abs(float(ref) / 2 - 5 / 16), 1e-14)
T, O = slater_pair(torch.tensor(2.0, dtype=F64), torch.tensor(2.7, dtype=F64), torch.tensor(1e-3, dtype=F64))
t0 = slater_onsite(torch.tensor(2.0, dtype=F64), torch.tensor(2.7, dtype=F64)).item()
report("T(R=1e-3 bohr) vs T(0) closed form, rel (limit is 3e-7 below T(0))", abs(T.item() / t0 - 1), 1e-5)
info("O(R=1e-3 bohr) vs O(0)=a^3 b^3/(8 pi (a+b)^3)", f"{O.item():.10f} vs {8 * 2.7**3 / (8 * math.pi * 4.7**3):.10f}")

# no NaN, finite gradients at a == b and small R; gradient continuous through a = b
a = torch.tensor([2.0, 2.0, 2.0, 0.8, 6.0], dtype=F64, requires_grad=True)
b = torch.tensor([2.0, 2.0, 2.0 + 1e-12, 0.8, 6.0], dtype=F64, requires_grad=True)
R = torch.tensor([0.2 / BOHR, 5.0, 0.2 / BOHR, 0.2 / BOHR, 0.2 / BOHR], dtype=F64, requires_grad=True)
T, O = slater_pair(a, b, R)
g = torch.autograd.grad((T + O).sum(), (a, b, R))
finite = all(torch.isfinite(t).all().item() for t in (T, O, *g))
report("no NaN/inf in T, O and their gradients at a == b, R = 0.2 A (0 = finite)", 0.0 if finite else float("inf"), 0.0)
h = 1e-5
fd = (slater_pair(a.detach() + h, b.detach(), R.detach())[0] - slater_pair(a.detach() - h, b.detach(), R.detach())[0]) / (2 * h)
ga = torch.autograd.grad(slater_pair(a, b, R)[0].sum(), a)[0]
report("dT/da at a == b: autograd vs finite difference, max rel", ((fd - ga) / ga).abs().max().item(), 1e-8)
for dt in (F64, torch.float32):
    T, O = slater_pair(torch.tensor(0.8, dtype=dt), torch.tensor(6.0, dtype=dt), torch.tensor(60.0 / BOHR, dtype=dt))
    report(f"{str(dt)[6:]} at R = 60 A, a=0.8, b=6: finite, |T R - 1| and O", max(abs(T.item() * 60.0 / BOHR - 1), abs(O.item())), 1e-6 if dt != F64 else 1e-14)


# ------------------------------------------------------------------ derivative kernels vs quadrature (dipole terms)
def tensor(v, dt=F64):
    return torch.tensor(float(v), dtype=dt)


def dcoulomb_ref(a, b, R):
    """T'(R)/R and T''(R) by differentiating the Fourier integral under the integral sign."""

    def f1(k):
        return (mp.cos(k * R) / R - mp.sin(k * R) / (k * R * R)) * ghat(a, k) * ghat(b, k)

    def f2(k):
        return (-k * mp.sin(k * R) / R - 2 * mp.cos(k * R) / R**2 + 2 * mp.sin(k * R) / (k * R**3)) * ghat(a, k) * ghat(b, k)

    if R < 0.2:  # the integrand has decayed (k^-7) before it oscillates: plain quadrature

        def quad(f):
            return mp.quad(f, [0, 1, 4, 16, 64, 256, 1024, 4096, mp.inf])
    else:

        def quad(f):
            return mp.quadosc(f, [0, mp.inf], omega=R)

    return 2 / mp.pi * quad(f1) / R, 2 / mp.pi * quad(f2)


def limit_ref(a, b):  # T''(0) = lim T'/R = -(2/3 pi) int k^2 ghat_a ghat_b dk
    return -2 / (3 * mp.pi) * mp.quad(lambda k: k * k * ghat(a, k) * ghat(b, k), [0, 1, 4, 16, 64, mp.inf])


SMALL = [1e-3, 0.05]  # bohr: inside the series branch
err1 = err2 = e32a = e32b = 0.0
worst = ""
for a, b in PAIRS:
    for R in SMALL + RADII:
        r1, r2 = dcoulomb_ref(mp.mpf(a), mp.mpf(b), mp.mpf(R))
        for dt in (F64, torch.float32):
            T1, T2 = slater_pair_derivatives(tensor(a, dt), tensor(b, dt), tensor(R, dt))
            e1, e2 = abs(float(T1) / float(r1) - 1), abs(float(T2) / float(r2) - 1)
            if dt == F64:
                if max(e1, e2) > max(err1, err2):
                    worst = f"a={a} b={b} R={R:.3f}"
                err1, err2 = max(err1, e1), max(err2, e2)
            else:
                e32a, e32b = max(e32a, e1), max(e32b, e2)
report("T'/R vs Fourier quadrature, max rel err (64 points: a=b, a~b, R from 1e-3 bohr)", err1, 1e-10)
report("T'' vs Fourier quadrature, max rel err (same points)", err2, 1e-10)
info("worst float64 point", worst)
info("same points in float32, max rel err", f"T'/R {e32a:.2e}, T'' {e32b:.2e}")

# R = 0 exactly: both derivatives equal -a^3 b^3 / (6 (a+b)^3) = -(4 pi/3) O(0), also by quadrature
err = errq = 0.0
for a, b in PAIRS:
    lim = -(a**3) * b**3 / (6 * (a + b) ** 3)
    T1, T2 = slater_pair_derivatives(tensor(a), tensor(b), tensor(0.0))
    err = max(err, abs(T1.item() / lim - 1), abs(T2.item() / lim - 1))
    errq = max(errq, abs(float(limit_ref(mp.mpf(a), mp.mpf(b))) / lim - 1))
report("T'/R and T'' at R = 0 (tensor value 0) vs -a^3 b^3/(6 (a+b)^3), max rel", err, 1e-13)
report("that limit vs quadrature -(2/3 pi) int k^2 ghat_a ghat_b dk, max rel", errq, 1e-13)
cq = mp.mpf("2.941")
self_ref = mp.quad(lambda k: k * k * ghat(cq, k) ** 2, [0, 1, 4, 16, 64, mp.inf]) / (3 * mp.pi)
report("dipole self-energy coefficient: quadrature (1/3 pi) int k^2 ghat^2 dk vs c^3/96, rel (c = 2.941)", abs(float(self_ref) / (2.941**3 / 96) - 1), 1e-14)

# bounded for every R: |T'/R| never exceeds its R = 0 value; T'' stays finite
Rg = torch.logspace(-8, 2, 2001, dtype=F64)
bound = tmax = 0.0
for a, b in PAIRS:
    lim = a**3 * b**3 / (6 * (a + b) ** 3)
    T1, T2 = slater_pair_derivatives(tensor(a), tensor(b), Rg)
    bound, tmax = max(bound, (T1.abs().max().item() / lim) - 1), max(tmax, T2.abs().max().item() / lim)
report("sup over R in [1e-8, 100] bohr of |T'/R| / |T''(0)| - 1 (the R = 0 value is the bound)", bound, 1e-12)
report("sup over the same R of |T''| / |T''(0)| - 1", tmax - 1, 1e-12)

# derivatives of the cloud potential: V' = -Q(R)/R^2, V'' = 2 Q/R^3 - 4 pi rho(R), Q the enclosed charge
err = 0.0
for bq in (0.8, 2.0, 6.0):
    for R in SMALL + RADII:
        Q = mp.quad(lambda r: 4 * mp.pi * r * r * cloud(mp.mpf(bq), r), [0, R])
        V1, V2 = slater_potential_derivatives(tensor(bq), tensor(R))
        ref1, ref2 = -Q / mp.mpf(R) ** 3, 2 * Q / mp.mpf(R) ** 3 - 4 * mp.pi * cloud(mp.mpf(bq), mp.mpf(R))
        err = max(err, abs(float(V1) / float(ref1) - 1), abs(float(V2) / float(ref2) - 1))
    V1, V2 = slater_potential_derivatives(tensor(bq), tensor(0.0))
    err = max(err, abs(V1.item() / (-(bq**3) / 6) - 1), abs(V2.item() / (-(bq**3) / 6) - 1))
report("V'/R and V'' vs enclosed-charge quadrature (R from 1e-3 bohr) and -b^3/6 at R = 0, max rel err", err, 1e-11)

# screening functions v = 1/R - V and tau = 1/R - T, formed directly: relative accuracy out to R = 30 bohr
mp.mp.dps = 80


def tau_ref(a, b, R):  # textbook closed form at 80 digits (a != b divides by a^2 - b^2)
    if a == b:
        x = a * R
        return mp.exp(-x) * (1 + 11 * x / 16 + 3 * x**2 / 16 + x**3 / 48) / R
    A = b**4 * (1 + 2 * a * a / (a * a - b * b) + a * R / 2) / (a * a - b * b) ** 2
    B = a**4 * (1 + 2 * b * b / (b * b - a * a) + b * R / 2) / (a * a - b * b) ** 2
    return (A * mp.exp(-a * R) + B * mp.exp(-b * R)) / R


errv = errt = errt32 = 0.0
for a, b in PAIRS:
    for R in RADII + [30.0]:
        am, bm, Rm = mp.mpf(a), mp.mpf(b), mp.mpf(R)
        tau, _ = slater_pair_screening(tensor(a), tensor(b), tensor(R))
        errt = max(errt, abs(float(tau) / float(tau_ref(am, bm, Rm)) - 1))
        tau, _ = slater_pair_screening(tensor(a, torch.float32), tensor(b, torch.float32), tensor(R, torch.float32))
        a3, b3, R3 = (mp.mpf(float(tensor(t, torch.float32))) for t in (a, b, R))
        errt32 = max(errt32, abs(float(tau) / float(tau_ref(a3, b3, R3)) - 1))
        vref = mp.quad(lambda r: 4 * mp.pi * cloud(bm, r) * r * r * (1 / Rm - 1 / r), [Rm, 2 * Rm + 1, 4 * Rm + 8, mp.inf])
        errv = max(errv, abs(float(slater_potential_screening(tensor(b), tensor(R))) / float(vref) - 1))
mp.mp.dps = 30
report("tau = 1/R - T vs closed form at 80 digits, max rel err of tau itself (R up to 30 bohr)", errt, 1e-10)
report("v = 1/R - V vs outer-shell quadrature, max rel err of v itself", errv, 1e-12)
info("tau in float32, max rel err of tau itself (the float32 floor of the two-centre energies)", f"{errt32:.2e}")

# no NaN and finite gradients of the derivative kernels at R = 0 and a == b
a = torch.tensor([2.0, 2.0, 2.0 + 1e-12, 0.8, 6.0], dtype=F64, requires_grad=True)
b = torch.tensor([2.0, 2.5, 2.0, 0.8, 0.8], dtype=F64, requires_grad=True)
R = torch.tensor([0.0, 0.0, 0.2 / BOHR, 0.0, 1e-6], dtype=F64, requires_grad=True)
T1, T2 = slater_pair_derivatives(a, b, R)
V1, V2 = slater_potential_derivatives(a, R)
g = torch.autograd.grad((T1 + T2 + V1 + V2).sum(), (a, b, R))
finite = all(torch.isfinite(t).all().item() for t in (T1, T2, V1, V2, *g))
report("no NaN/inf in T'/R, T'', V'/R, V'' and their gradients at R = 0 and a == b (0 = finite)", 0.0 if finite else float("inf"), 0.0)

# ------------------------------------------------------------------ far field (item 3)
g = torch.Generator().manual_seed(1)
d = load("dev", 1, "cpu", F64)
z, frag = d["z"], d["frag"]
valence = torch.tensor([0, 1, 0, 0, 0, 0, 4, 0, 6], dtype=F64)[z]
nA = int((frag == 0).sum())
for shift in (30.0, 60.0):
    x = d["x"][:4].clone()
    x[:, nA:, 0] += shift
    pop = valence * (1 + 0.2 * (torch.rand(4, z.numel(), generator=g, dtype=F64) - 0.5))
    pop = torch.stack([pop * 0.8, pop * 0.2], dim=-1)  # fixed populations of two clouds
    mu = 0.3 * torch.randn(4, z.numel(), 3, generator=g, dtype=F64)
    inter = []
    for _ in range(2):
        b = 0.8 + 5.2 * torch.rand(4, z.numel(), 2, generator=g, dtype=F64)  # exponents anywhere in [0.8, 6]
        c = 0.8 + 5.2 * torch.rand(4, z.numel(), generator=g, dtype=F64)  # dipole-cloud exponents too

        def elst(sel):
            xs = x[:, sel] / BOHR
            f = SlaterField(xs[:, None, :, :] - xs[:, :, None, :], valence[sel], b[:, sel], c[:, sel])
            return f.charge_energy(pop[:, sel]) + f.dipole_energy(pop[:, sel], mu[:, sel])

        inter.append(elst(slice(None)) - elst(slice(0, nA)) - elst(slice(nA, None)))
    # point charges and dipoles of the same atoms
    q = valence - pop.sum(-1)
    xb = x / BOHR
    yy = xb[:, None, nA:] - xb[:, :nA, None]
    RR = yy.norm(dim=-1)
    uu = yy / RR[..., None]
    qa, qb, ma, mb = q[:, :nA, None], q[:, None, nA:], mu[:, :nA, None], mu[:, None, nA:]
    au, bu = (ma * uu).sum(-1), (mb * uu).sum(-1)
    point = (qa * qb / RR + (qb * au - qa * bu) / RR**2 + ((ma * mb).sum(-1) - 3 * au * bu) / RR**3).sum((1, 2))
    report(f"far field, fragments +{shift:.0f} A: interaction energy change under new exponents at fixed N, mu [Hartree]", (inter[0] - inter[1]).abs().max().item(), 1e-10)
    report(f"far field, +{shift:.0f} A: interaction vs point charges + point dipoles [Hartree]", (inter[0] - point).abs().max().item(), 1e-10)
    info(f"size of that interaction at +{shift:.0f} A", f"{inter[0].abs().max().item():.3e} Hartree")


# ------------------------------------------------------------------ Slater dipole clouds in SlaterField
# (a) the dipole energy is the limit of two opposite Slater charges: atom i gets two probe clouds of exponent
# c_i and populations -+|mu|/(2h) at x_i +- h mu/|mu| (charge = -population), and the plain charge energy of
# cores, clouds and probes must tend to charge_energy + dipole_energy, the self-energy c^3 mu^2/96 included
# (it is the probes' on-site energy minus their mutual attraction). Richardson in h removes the h^2 term.
g = torch.Generator().manual_seed(5)
d1 = load("dev", 1, "cpu", F64)
z1 = d1["z"]
n1 = z1.numel()
zv1 = torch.tensor([0, 1, 0, 0, 0, 0, 4, 0, 6], dtype=F64)[z1]
xb = d1["x"][:3] / BOHR
bb = 0.8 + 5.2 * torch.rand(3, n1, 2, generator=g, dtype=F64)
cc = 0.8 + 5.2 * torch.rand(3, n1, generator=g, dtype=F64)
pp = zv1[:, None] * torch.tensor([0.8, 0.2], dtype=F64) * (1 + 0.2 * (torch.rand(3, n1, 2, generator=g, dtype=F64) - 0.5))
mm = 0.5 * torch.randn(3, n1, 3, generator=g, dtype=F64)
full = SlaterField(xb[:, None] - xb[:, :, None], zv1, bb, cc)
target = full.charge_energy(pp) + full.dipole_energy(pp, mm)


def probes(h):
    norm = mm.norm(dim=-1, keepdim=True)
    xs = torch.cat([xb, xb + h * mm / norm, xb - h * mm / norm], dim=1)
    bs = torch.cat([bb, cc[..., None].expand(-1, -1, 2), cc[..., None].expand(-1, -1, 2)], dim=1)
    amount = torch.cat([norm / (2 * h), torch.zeros_like(norm)], dim=-1)
    f = SlaterField(xs[:, None] - xs[:, :, None], torch.cat([zv1, torch.zeros(2 * n1, dtype=F64)]), bs)
    return f.charge_energy(torch.cat([pp, -amount, amount], dim=1))


h = 2e-3
rich = (4 * probes(h) - probes(2 * h)) / 3
report("dipole energy (charge, dipole-dipole, self) vs two displaced Slater charges, h -> 0 by Richardson, rel", ((rich - target) / full.dipole_energy(pp, mm)).abs().max().item(), 1e-7)
info("sizes there [Hartree]", f"dipole energy {full.dipole_energy(pp, mm).abs().max().item():.3f}, of which self {(cc**3 / 96 * mm.square().sum(-1)).sum(-1).max().item():.3f}")

# (b) the field of :meth:`SlaterField.field` is minus the gradient of the two-centre dipole energy with respect to mu
mu_leaf = mm.clone().requires_grad_(True)
two_centre = full.dipole_energy(pp, mu_leaf) - (cc**3 / 96 * mu_leaf.square().sum(-1)).sum(-1)
grad = torch.autograd.grad(two_centre.sum(), mu_leaf)[0]
report("field: F_i = -dE_two-centre/dmu_i, max abs difference [a.u.]", (grad + full.field(pp, mm, full.mask)).abs().max().item(), 1e-12)

# (c) forces of the dipole energy at fixed N, mu: autograd through the analytic kernels vs finite differences
xl = xb.clone().requires_grad_(True)


def dip(xx):
    return SlaterField(xx[:, None] - xx[:, :, None], zv1, bb, cc).dipole_energy(pp, mm)


gx = torch.autograd.grad(dip(xl).sum(), xl)[0]
uu = torch.randn(xb.shape, generator=g, dtype=F64)
uu /= uu.flatten(1).norm(dim=1)[:, None, None]
h = 1e-3
fd = (8 * (dip(xb + h * uu) - dip(xb - h * uu)) - (dip(xb + 2 * h * uu) - dip(xb - 2 * h * uu))) / (12 * h)
report("dipole energy at fixed N, mu: position gradient vs 4-point finite difference, rel", ((fd - (gx * uu).sum((1, 2))).abs() / gx.flatten(1).norm(dim=1)).max().item(), 1e-8)

# (d) two atoms pushed together: everything stays finite, and the dipole-dipole energy tends to its analytic limit
ca, cb = 2.941, 1.921
mu2 = torch.tensor([[[0.7, -0.4, 0.3], [-0.2, 0.9, 0.5]]], dtype=F64)
lim = ca**3 / 96 * mu2[0, 0].square().sum() + cb**3 / 96 * mu2[0, 1].square().sum() + ca**3 * cb**3 / (6 * (ca + cb) ** 3) * (mu2[0, 0] * mu2[0, 1]).sum()
none = torch.zeros(1, 2, 2, dtype=F64)
worst_lim = 0.0
scan = []
for Rc in (1e-8, 1e-4, 1e-2, 0.2 / BOHR, 1.0, 3.0, 10.0):
    yy = torch.tensor([[0.0, 0.0, 0.0], [0.3 * Rc, -0.5 * Rc, math.sqrt(1 - 0.34) * Rc]], dtype=F64)[None]
    f2 = SlaterField(yy[:, None] - yy[:, :, None], torch.zeros(2, dtype=F64), torch.full((1, 2, 2), 2.0, dtype=F64), torch.tensor([[ca, cb]], dtype=F64))
    e = f2.dipole_energy(none, mu2).item()
    scan.append(f"{Rc:.0e}: {e:+.6f}")
    if Rc <= 1e-4:
        worst_lim = max(worst_lim, abs(e / lim.item() - 1))
report("two bare dipole clouds at R = 1e-8 and 1e-4 bohr: energy vs c_a^3 mu_a^2/96 + c_b^3 mu_b^2/96 + c_a^3 c_b^3 mu_a.mu_b/(6 (c_a+c_b)^3), rel", worst_lim, 1e-7)
info("that energy against R [bohr -> Hartree] (limit %.6f; the point-dipole form diverges as R^-3)" % lim.item(), ", ".join(scan))
same = SlaterField(yy[:, None] * 1e-9 - yy[:, :, None] * 1e-9, torch.zeros(2, dtype=F64), torch.full((1, 2, 2), 2.0, dtype=F64), torch.tensor([[ca, ca]], dtype=F64))
report("two coincident dipole clouds of one exponent = one cloud with the summed dipole: energy vs c^3 |mu_a + mu_b|^2/96, rel", abs(same.dipole_energy(none, mu2).item() / (ca**3 / 96 * (mu2[0, 0] + mu2[0, 1]).square().sum().item()) - 1), 1e-12)
# cores and clouds present, random exponents, populations and dipoles of size 1 e bohr: compress one pair
gq = torch.Generator().manual_seed(6)
finite, low, text = True, float("inf"), []
for trial in range(20):
    zq = torch.tensor([[1.0, 1.0], [4.0, 6.0], [6.0, 6.0], [1.0, 6.0]], dtype=F64)[trial % 4]
    bq = 0.8 + 5.2 * torch.rand(1, 2, 2, generator=gq, dtype=F64)
    cq2 = 0.8 + 5.2 * torch.rand(1, 2, generator=gq, dtype=F64)
    pq = zq[:, None] * torch.tensor([0.8, 0.2], dtype=F64) * (1 + 0.4 * (torch.rand(1, 2, 2, generator=gq, dtype=F64) - 0.5))
    mq = torch.randn(1, 2, 3, generator=gq, dtype=F64)
    mq = 1.0 / BOHR * mq / mq.norm(dim=-1, keepdim=True)  # |mu| = 1 e A, the bound of the model
    es = []
    for Rc in (0.2 / BOHR, 0.05 / BOHR, 1e-3, 30.0):
        yy = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, Rc]], dtype=F64)[None]
        fq = SlaterField(yy[:, None] - yy[:, :, None], zq, bq, cq2)
        es.append((fq.charge_energy(pq) + fq.dipole_energy(pq, mq)).item() - zq[0].item() * zq[1].item() / Rc)
    finite = finite and all(math.isfinite(v) for v in es)
    low = min(low, es[0] + zq[0].item() * zq[1].item() / (0.2 / BOHR) - es[3] - zq[0].item() * zq[1].item() / 30.0)
    text.append(max(abs(es[0] - es[2]), abs(es[1] - es[2])))
report("20 random atom pairs with |mu| = 1 e A: energy finite at 0.2 A, 0.05 A and 1e-3 bohr (0 = yes)", 0.0 if finite else float("inf"), 0.0)
info("same pairs: lowest E(0.2 A) - E(30 bohr) [Hartree]", f"{low:.2f} (electrostatics alone is not repulsive: a core inside a tighter, charged cloud is attracted, the united-atom limit; in the model the wall is E_exch)")
# the dipole-dipole energy plus the self-energies is the Coulomb energy of the total dipolar density: never negative
posmin = float("inf")
for squeeze in (1.0, 0.3, 0.05, 1e-3):
    xq = squeeze * xb
    for _ in range(4):
        mr = torch.randn(3, n1, 3, generator=gq, dtype=F64)
        fq = SlaterField(xq[:, None] - xq[:, :, None], torch.zeros(n1, dtype=F64), bb, 0.8 + 5.2 * torch.rand(3, n1, generator=gq, dtype=F64))
        posmin = min(posmin, (fq.dipole_energy(torch.zeros_like(pp), mr) / mr.square().sum((1, 2))).min().item())
report("dipole-dipole + self energy of 10 random dipoles is positive, geometries scaled by 1, 0.3, 0.05, 1e-3 (value = -min E/|mu|^2)", -posmin, 0.0)
info("same pairs: everything except the core repulsion Z_a Z_b/R changes between 0.2 A and 1e-3 bohr by at most", f"{max(text):.3f} Hartree (bounded; the core repulsion alone is {1.0 / (0.2 / BOHR):.2f} Z_a Z_b)")

# ------------------------------------------------------------------ on-site energy as a difference from the reference atom
b0 = torch.tensor([0, 2.941, 0, 0, 0, 0, 1.921, 0, 2.620], dtype=F64)[z1][:, None] * torch.tensor([1.0, 0.6], dtype=F64)
p0 = zv1[:, None] * torch.tensor([0.9, 0.1], dtype=F64)
x64 = (d1["x"][:32].float().double()) / BOHR
for label, amp in (("1 % from the reference", 0.01), ("30 % from the reference", 0.3)):
    db = (b0 * torch.expm1(amp * torch.randn(32, n1, 2, generator=g, dtype=F64))).float().double()
    dp = (amp * torch.randn(32, n1, 2, generator=g, dtype=F64) * p0).float().double()
    res = {}
    for dt in (F64, torch.float32):
        xs = x64.to(dt)
        f = SlaterField(xs[:, None] - xs[:, :, None], zv1.to(dt), b0.to(dt) + db.to(dt))
        ref = SlaterField(xs[:1, None] - xs[:1, :, None], zv1.to(dt), b0.to(dt)[None])
        pop = p0.to(dt) + dp.to(dt)
        res[dt] = (f.onsite_difference(p0.to(dt), dp.to(dt), b0.to(dt), db.to(dt)), f.onsite_energy(pop) - ref.onsite_energy(p0.to(dt)[None]), f.pair_energy(pop, -dp.to(dt).sum(-1)))
    exact = res[F64][1]
    if amp == 0.01:
        report("on-site difference form vs difference of the two totals, float64, max abs [Hartree]", (res[F64][0] - exact).abs().max().item(), 1e-11)
    e_diff = HARTREE * (res[torch.float32][0].double() - res[F64][0]).abs().max().item()
    e_tot = HARTREE * (res[torch.float32][1].double() - exact).abs().max().item()
    e_pair = HARTREE * (res[torch.float32][2].double() - res[F64][2]).abs().max().item()
    info(f"float32 error of the electrostatic parts, atoms {label}, 32 frames, max [eV]", f"on-site as coded {e_diff:.2e} (value {HARTREE * exact.abs().max().item():.1f}); on-site as total minus reference {e_tot:.2e} (totals {HARTREE * ref.onsite_energy(p0[None].float()).abs().item():.0f}); two-centre as coded {e_pair:.2e} (value {HARTREE * res[F64][2].abs().max().item():.1f})")
    if amp == 0.01:
        report("float32 on-site difference, atoms 1 % from the reference: max error [eV]", e_diff, 2e-5)
        report("float32 two-centre energy (q, v, tau form), same atoms: max error [eV]", e_pair, 2e-4)

# ------------------------------------------------------------------ model
CONFIGS = {
    "default": {},
    "all-on": {"exch_all": True, "induction": True, "response": 2},
    "one-cloud-roles": {"clouds": 1, "roles": True, "response": 0},
    "saturated-dipoles": {"induction": True, "dipole_gain": 30.0},  # raw moments far above mu_max: the tanh bound is active
    "untrained": {"amplitude": 0.0},  # density head exactly zero: raw moment exactly 0, the series branch of tanh(s)/s
}


def randomised(cfg, seed=0, dtype=F64, amplitude=1.0):
    """Model with every parameter perturbed, so the zero-initialised density head is active.

    ``dipole_gain`` (not a model option) multiplies the dipole coefficients of the density head;
    ``amplitude`` scales the perturbation (0: the model as constructed).
    """
    cfg = dict(cfg)
    gain = cfg.pop("dipole_gain", 1.0)
    amplitude = cfg.pop("amplitude", amplitude)
    torch.manual_seed(seed)
    m = build("seam", cfg, shift=0.0, scale=1.0, dtype=dtype)
    with torch.no_grad():
        for name, p in m.named_parameters():
            p.add_(amplitude * (0.3 * torch.randn_like(p) if name.startswith("density") else 0.1 * torch.randn_like(p)))
        m.density.weight[2 + 2 * m.K :] *= gain
        m.density.bias[2 + 2 * m.K :] *= gain
    return m.eval().requires_grad_(False)


def call(model, framer, x):
    with torch.enable_grad():
        out = model(framer(x))
    return out["graphs", "energy"].detach(), out["atoms", "forces"].detach().reshape(x.shape), out


info("parameters (default config)", str(sum(p.numel() for p in build("seam", {}, shift=0.0, scale=1.0, dtype=F64).parameters())))
gen = torch.Generator().manual_seed(2)
for cname, cfg in CONFIGS.items():
    model = randomised(cfg)
    worst = dict(fd=0.0, rot=0.0, rotF=0.0, tr=0.0, trF=0.0, perm=0.0, permF=0.0, net=0.0, charge=0.0, sep=0.0, sep0=0.0)
    popmin, raw, mumax, mumean = float("inf"), 0.0, 0.0, 0.0
    for s in SYSTEMS:
        d = load("dev", s, "cpu", F64)
        strong = d["strong"].nonzero()[:3, 0]
        weak = (~d["strong"]).nonzero()[:3, 0]
        x = d["x"][torch.cat([strong, weak])]
        z = d["z"]
        framer = Framer(z, typed=cfg.get("roles", False))
        e, f, out = call(model, framer, x)
        if not f.abs().max().item() > 0:
            raise SystemExit("zero forces: the finite-difference check would be vacuous")
        n = z.numel()
        nA = 4 if n == 10 else 6
        q = out["atoms", "charge"].reshape(-1, n)
        worst["charge"] = max(worst["charge"], q[:, :nA].sum(1).abs().max().item(), q[:, nA:].sum(1).abs().max().item())
        popmin = min(popmin, (model.valence[framer.z] - q).min().item())
        if model.dipoles:
            mumax = max(mumax, out["atoms", "dipole"].norm(dim=-1).max().item())
            mumean = max(mumean, out["atoms", "dipole"].norm(dim=-1).mean().item())
        # forces: 4-point central difference along random unit directions
        u = torch.randn(x.shape, generator=gen, dtype=F64)
        u /= u.flatten(1).norm(dim=1)[:, None, None]
        h = 1e-3
        E = lambda t: call(model, framer, x + t * u)[0]  # noqa: E731
        fd = -(8 * (E(h) - E(-h)) - (E(2 * h) - E(-2 * h))) / (12 * h)
        proj = (f * u).sum((1, 2))
        worst["fd"] = max(worst["fd"], ((fd - proj).abs() / f.flatten(1).norm(dim=1)).max().item())
        qm, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=F64))
        qm = qm * torch.sign(torch.linalg.det(qm))
        er, fr, _ = call(model, framer, x @ qm.T)
        et, ft, _ = call(model, framer, x + torch.tensor([3.0, -2.0, 1.0], dtype=F64))
        perm = torch.arange(n)
        perm[2], perm[3] = 3, 2  # two H of the first molecule: same element, role and fragment
        ep, fp, _ = call(model, framer, x[:, perm])
        fs = f.abs().max().item()
        worst["rot"] = max(worst["rot"], (er - e).abs().max().item())
        worst["rotF"] = max(worst["rotF"], (fr - f @ qm.T).abs().max().item() / fs)
        worst["tr"] = max(worst["tr"], (et - e).abs().max().item())
        worst["trF"] = max(worst["trF"], (ft - f).abs().max().item() / fs)
        worst["perm"] = max(worst["perm"], (ep - e).abs().max().item())
        worst["permF"] = max(worst["permF"], (fp - f[:, perm]).abs().max().item() / fs)
        worst["net"] = max(worst["net"], f.sum(1).abs().max().item() / fs)
        # separation: second molecule moved 60 A away; monomers as their own frames
        xs = x.clone()
        xs[:, nA:, 0] += 60.0
        eab, _, oab = call(model, framer, xs)
        fa = Framer(framer.z[:nA], frag=torch.zeros(nA, dtype=torch.long))
        fb = Framer(framer.z[nA:], frag=torch.zeros(n - nA, dtype=torch.long))
        ea, _, oa = call(model, fa, xs[:, :nA])
        eb, _, ob = call(model, fb, xs[:, nA:])
        point = torch.zeros_like(eab)
        if model.electrostatics:
            qa, qb = oa["atoms", "charge"].reshape(-1, nA, 1), ob["atoms", "charge"].reshape(-1, 1, n - nA)
            yy = (xs[:, None, nA:] - xs[:, :nA, None]) / BOHR
            RR = yy.norm(dim=-1)
            uu = yy / RR[..., None]
            point = qa * qb / RR
            if model.dipoles:
                ma, mb = oa["atoms", "dipole"].reshape(-1, nA, 1, 3) / BOHR, ob["atoms", "dipole"].reshape(-1, 1, n - nA, 3) / BOHR
                au, bu = (ma * uu).sum(-1), (mb * uu).sum(-1)
                point = point + (qb * au - qa * bu) / RR**2 + ((ma * mb).sum(-1) - 3 * au * bu) / RR**3
            point = HARTREE * point.sum((1, 2))
        raw = max(raw, (eab - ea - eb).abs().max().item())
        worst["sep"] = max(worst["sep"], (eab - ea - eb - point).abs().max().item())
        if cname == "default":
            info(f"C{s} reference on-site energy excluded from the model energy [eV]", f"{model.onsite_ref[framer.z].sum().item():.3f}")
            m0 = randomised({"electrostatics": False})
            worst["sep0"] = max(worst["sep0"], (call(m0, framer, xs)[0] - call(m0, fa, xs[:, :nA])[0] - call(m0, fb, xs[:, nA:])[0]).abs().max().item())
            info(f"C{s} energies of the random model [eV]", f"{e.min().item():.1f} .. {e.max().item():.1f}; max |F| {fs:.1f} eV/A")
    t = f"[{cname}] "
    report(t + "forces: autograd vs 4-point finite difference, max |dF.u| / |F| (12 frames, 6 below 1.95 A)", worst["fd"], 1e-8)
    report(t + "rotation, energy change [eV] (was relative to the -2840 eV offset: 1e-12 of it = 2.8e-9 eV)", worst["rot"], 1e-9)
    report(t + "rotation, force change / max |F|", worst["rotF"], 1e-10)
    report(t + "translation, energy change [eV]", worst["tr"], 1e-9)
    report(t + "translation, force change / max |F|", worst["trF"], 1e-10)
    report(t + "permutation of two equivalent H, energy change [eV]", worst["perm"], 1e-9)
    report(t + "permutation, force change / max |F|", worst["permF"], 1e-10)
    report(t + "net force / max |F|", worst["net"], 1e-10)
    report(t + "fragment charge, max |sum q| [e]", worst["charge"], 1e-12)
    report(t + "smallest atom population is positive (value = -min N)", -popmin, 0.0)
    report(t + "largest atomic dipole / mu_max - 1 (mu_max = 1 e A)", mumax - 1.0, 0.0)
    info(t + "atomic dipoles [e A]", f"max {mumax:.4f}, mean {mumean:.4f}")
    if model.induction:
        info(t + "separation at 60 A with induction on: |E_AB - E_A - E_B - E_point| [eV] (induction is a real R^-6 term)", f"{worst['sep']:.3e}")
    else:
        report(t + "separation at 60 A: |E_AB - E_A - E_B - E_point(q, mu of the monomers)| [eV]", worst["sep"], 1e-8)
    info(t + "separation at 60 A: raw |E_AB - E_A - E_B| [eV] (the point-multipole interaction itself)", f"{raw:.3e}")
    if cname == "default":
        report(t + "separation at 60 A, electrostatics off: |E_AB - E_A - E_B| [eV]", worst["sep0"], 1e-8)

# ------------------------------------------------------------------ switches
d = load("dev", 1, "cpu", F64)
framer = Framer(d["z"])
x = d["x"][:4]
vals = {}
for name, cfg in {
    "all off": {"electrostatics": False, "exchange": False},
    "no elst": {"electrostatics": False},
    "no dipoles": {"dipoles": False},
    "no exchange": {"exchange": False},
    "no response": {"response": 0},
    "induction": {"induction": True},
    "default": {},
}.items():
    m = randomised(cfg)
    e, f, out = call(m, framer, x)
    vals[name] = e
    ok = torch.isfinite(e).all().item() and torch.isfinite(f).all().item()
    extra = ""
    if name == "all off":
        ok = ok and (e - out["atoms", "energy"].reshape(4, -1).sum(1)).abs().max().item() < 1e-12 and ("atoms", "charge") not in out.keys(include_nested=True)
        extra = " (energy = sum of atom energies, no charge column)"
    report(f"switch '{name}': finite energy and forces{extra} (0 = yes)", 0.0 if ok else float("inf"), 0.0)
info("mean energy change when a part is switched off [eV]", ", ".join(f"{k}: {(vals[k] - vals['default']).mean().item():+.2f}" for k in vals if k != "default"))

# ------------------------------------------------------------------ coincident exponents and a 0.2 A contact in the model
model = randomised({"exch_all": True, "induction": True})
with torch.no_grad():
    model.ref_width[:, 1] = model.ref_width[:, 0]  # both clouds of every species: the same exponent
    model.width_shift[:, 1] = model.width_shift[:, 0]
    model.density.weight[2 + model.K : 2 + 2 * model.K] = 0.0
    model.density.bias[2 + model.K : 2 + 2 * model.K] = 0.0
xc = x.clone()
xc[:, 4] = xc[:, 1] + torch.tensor([0.2, 0.0, 0.0], dtype=F64)  # methanol C placed 0.2 A from the formaldehyde O
e, f, _ = call(model, framer, xc)
report("model with equal exponents on every cloud and a 0.2 A contact: finite E and F (0 = yes)", 0.0 if (torch.isfinite(e).all() and torch.isfinite(f).all()) else float("inf"), 0.0)
u = torch.randn(xc.shape, generator=gen, dtype=F64)
u /= u.flatten(1).norm(dim=1)[:, None, None]
h = 1e-4
E = lambda t: call(model, framer, xc + t * u)[0]  # noqa: E731
fd = -(8 * (E(h) - E(-h)) - (E(2 * h) - E(-2 * h))) / (12 * h)
report("same geometry: forces vs finite difference, max |dF.u| / |F|", ((fd - (f * u).sum((1, 2))).abs() / f.flatten(1).norm(dim=1)).max().item(), 1e-8)
info("energies there [eV] (before the cloud fields: about -2.2e5, the undamped induction)", ", ".join(f"{v:.1f}" for v in e.tolist()))

# ------------------------------------------------------------------ compression scan of the model (boundedness)
# One atom is moved onto another along x: O(A)..C(B) between the molecules, C=O and H..H inside molecule A.
# Dipoles on, random parameters; also with induction, and with the dipoles driven into their bound.
SCAN = (2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01)
for cname, cfg in (("default", {}), ("all-on", CONFIGS["all-on"]), ("saturated-dipoles", CONFIGS["saturated-dipoles"])):
    finite, rise, lines = True, float("inf"), []
    for seed in range(3):
        model = randomised(cfg, seed=seed)
        e0 = call(model, framer, x)[0]
        for i, j in ((1, 4), (0, 1), (2, 3)):
            es = []
            for dist in SCAN:
                xc = x.clone()
                xc[:, j] = xc[:, i] + torch.tensor([dist, 0.0, 0.0], dtype=F64)
                e, f, _ = call(model, framer, xc)
                finite = finite and bool(torch.isfinite(e).all() and torch.isfinite(f).all())
                es.append(e - e0)
            rise = min(rise, es[SCAN.index(0.2)].min().item())
            if seed == 0:
                lines.append(f"atoms {i},{j}: " + ", ".join(f"{dist} A {v.min().item():+.0f}" for dist, v in zip(SCAN, es)))
    report(f"[{cname}] one atom pushed onto another, 2 A to 0.01 A, 3 pairs x 3 parameter draws x 4 frames: E and F finite (0 = yes)", 0.0 if finite else float("inf"), 0.0)
    if cname == "saturated-dipoles":
        # every atom carries 1 e A here, about 25 eV of dipole self-energy on an H; two H pushed together can cancel
        # their dipoles and release it, which the 72 eV core repulsion of H..H at 0.2 A does not always outweigh
        info(f"[{cname}] same: lowest E(0.2 A) - E(frame) [eV] (finite; not required to be repulsive, see the comment in the script)", f"{rise:+.1f}")
    else:
        report(f"[{cname}] same: E(0.2 A) - E(frame) > 0, repulsive (value = -min [eV])", -rise, 0.0)
    for line in lines:
        info(f"[{cname}] E(d) - E(frame), lowest of 4 frames [eV]", line)

# ------------------------------------------------------------------ float32 against float64
# Same parameters and the same float32-representable positions in both precisions. The model energy excludes the
# reference on-site energy (onsite_ref); with it the energies were about -2840 eV and the float32 error of the
# previous version of seam.py, measured with this protocol, was 1.2e-3 eV (max) / 4.2e-4 eV (rms) in the energy
# and 1.5e-4 / 2.0e-5 eV/A in the forces.
xs32 = d["x"][:64].float()
for label, amplitude, tol_e, tol_f in (("untrained model (atoms at the reference)", 0.0, 2e-4, 1e-4), ("random parameters", 1.0, 5e-4, 2e-4)):
    for cname in ("default", "all-on"):
        m64 = randomised(CONFIGS[cname], amplitude=amplitude)
        m32 = randomised(CONFIGS[cname], dtype=torch.float32, amplitude=amplitude)
        m32.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
        m64.load_state_dict({k: v.double() for k, v in m32.state_dict().items()})
        e64, f64, _ = call(m64, framer, xs32.double())
        e32, f32, _ = call(m32, Framer(d["z"]), xs32)
        de, df = (e32.double() - e64).abs(), (f32.double() - f64).abs()
        report(f"float32 vs float64, {label}, [{cname}], 64 real frames: max |dE| [eV]", de.max().item(), tol_e)
        report(f"float32 vs float64, {label}, [{cname}]: max |dF| [eV/A]", df.max().item(), tol_f)
        info("  rms", f"dE {de.square().mean().sqrt().item():.2e} eV of |E| <= {e64.abs().max().item():.1f}; dF {df.square().mean().sqrt().item():.2e} eV/A of |F| <= {f64.abs().max().item():.1f}; reference excluded {m64.onsite_ref[framer.z].sum().item():.1f} eV")

# ------------------------------------------------------------------ compile trace
# The positions are marked as a live leaf before the traced call (``Derivative.mark_leaves``, the
# eager prologue of the repo; ``infer.py`` hands the op ``requires_grad`` positions the same way).
for cname, cfg in CONFIGS.items():
    model = randomised(cfg)
    fr = Framer(d["z"], typed=cfg.get("roles", False))
    model(fr(x))  # one eager forward first
    summary = Compiler.explain(model, model.derivative.mark_leaves(fr(x)))
    report(f"[{cname}] dynamo explain of energy + forces: graph breaks (graphs = {summary.graph_count})", float(summary.graph_break_count if summary.graph_count == 1 else float("inf")), 0.0)
    for reason, site in zip(summary.break_reasons, summary.break_sites):
        info("break", f"{site}: {reason[:300]}")
    if cname == "default":
        bare = Compiler.explain(model, fr(x))
        info("without the prologue (leaf made inside the traced region)", f"graphs {bare.graph_count}, breaks {bare.graph_break_count}, at {sorted(set(bare.break_sites))} (torch {torch.__version__})")
        ref = build("overlap", {}, shift=0.0, scale=1.0, dtype=F64).eval().requires_grad_(False)
        ref(fr(x))
        o1, o2 = Compiler.explain(ref, ref.derivative.mark_leaves(fr(x))), Compiler.explain(ref, fr(x))
        info("control, overlap.py under the same two protocols", f"breaks {o1.graph_break_count} with prologue, {o2.graph_break_count} without")

print(f"\n{'ALL PASS' if not FAILED else f'{len(FAILED)} FAILED'}")
for name in FAILED:
    print("  failed:", name)
