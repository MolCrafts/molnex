"""Identity checks of ``seam2.py`` on CPU, float64, random (untrained) parameters. No training.

Run from ``benchmarks/dimer`` with the environment of ``gpu/env.sh`` (CPU only)::

    $PY theory/seam2_checks.py            # everything except the timing
    $PY theory/seam2_checks.py timing     # eager CPU timing against seam.py
    $PY theory/seam2_checks.py timing compiled seam2      # one model through torch.compile (seam, seam2, seam2-notransfer, ...)

Prints one PASS/FAIL line per check with the measured number and its tolerance, and INFO lines for
numbers that have no tolerance. The kernels shared with ``seam.py`` are checked by ``theory/seam_checks.py``.

The induction and dispersion terms (``induction``, ``dispersion``; off by default) are checked in the blocks
marked "induced dipoles" and "induction and dispersion"; the model-level loops run them as the configurations
``both-on``, ``induction``, ``dispersion-only`` and others of ``CONFIGS``. One number needs another interpreter:
the RHF/6-31G* finite-field polarizabilities (``QM_SCRIPT``, run with ``QM_PYTHON`` when it exists, otherwise
the stored values ``QM_STORED`` of the same calculation).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import mpmath as mp
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import SYSTEMS, Framer, load  # noqa: E402
from models import build  # noqa: E402
from seam import BOHR, HARTREE, SlaterField, slater_pair, slater_pair_derivatives, slater_potential  # noqa: E402
from seam2 import InducedField, MultipoleField, SlaterLadder  # noqa: E402

from molix.compile import Compiler  # noqa: E402

torch.set_num_threads(16)
torch.manual_seed(0)
F64 = torch.float64
FAILED = []
TIMING = len(sys.argv) > 1 and sys.argv[1] == "timing"
#: seam2.py as it was before the induction and dispersion terms (kept outside the repository; optional)
PREVIOUS = "/tmp/claude-0/s/775398661956/scratchpad/ind_backup/seam2.py"
#: energies [eV] of that file for ``randomised({})`` (seed 0, float64, 16 threads) on the first four dev frames of C1 and C5
GOLDEN = {
    1: ("0x1.a0734e8799426p+7", "0x1.4f2a4ea480945p+7", "0x1.93bfdf581a1f5p+7", "0x1.65254b8b58371p+7"),
    5: ("0x1.6c380153df108p+7", "0x1.8eee444e081b3p+7", "0x1.35539d9777911p+7", "0x1.5ca263a0af7b3p+7"),
}
#: interpreter with pyscf, and the finite-field RHF/6-31G* polarizability it is asked for (stdin: geometries [Å], stdout: tensors [bohr^3])
QM_PYTHON = "/mdata/lijichen/molcrafts/corpora/runtime/qm-venv/bin/python"
QM_SCRIPT = """
import json, sys
import numpy as np
from pyscf import gto, scf

def alpha(symbols, xyz, h=0.002):
    mol = gto.M(atom=[(s, tuple(r)) for s, r in zip(symbols, xyz)], basis="6-31g*", unit="Angstrom", verbose=0)
    h0 = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    r = mol.intor("int1e_r")

    def dipole(field):
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.get_hcore = lambda *a: h0 + np.einsum("x,xij->ij", field, r)
        mf.kernel()
        return mf.dip_moment(unit="AU", verbose=0)

    out = np.zeros((3, 3))
    for b in range(3):
        f = np.zeros(3)
        f[b] = h
        out[:, b] = (dipole(f) - dipole(-f)) / (2 * h)
    return out

jobs = json.load(sys.stdin)
print(json.dumps({k: alpha(v["symbols"], v["xyz"]).tolist() for k, v in jobs.items()}))
"""
#: its result for the two molecules of dev frame 0 of C1 (2026-12-26, pyscf of QM_PYTHON), used when QM_PYTHON is absent
QM_STORED = {
    "formaldehyde": [[8.844590955330744, 0.6520031880157262, 3.269420509802501], [0.6520837618309017, 18.66068453145875, -1.0250384383878597], [3.2693818094027827, -1.0251327120507914, 11.943494053705816]],
    "methanol": [[13.220854436649887, -0.07818600726494651, 0.1739947758245819], [-0.07820054863216797, 13.242202764861988, 1.002701174740217], [0.17398759565045996, 1.0027309565923126, 17.573865011290213]],
}
#: dipole oscillator strength C6 of the homodimers [atomic units] (Kumar and Meath; quoted from memory, for orientation only)
C6_LITERATURE = {"formaldehyde": 165.2, "methanol": 222.0}


def report(name: str, value: float, tol: float) -> None:
    ok = math.isfinite(value) and value <= tol
    if not ok:
        FAILED.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.3e} (tol {tol:.0e})", flush=True)


def info(name: str, text: str) -> None:
    print(f"INFO  {name}: {text}", flush=True)


def tensor(v, dt=F64):
    return torch.tensor(float(v), dtype=dt)


def randomised(cfg, seed=0, dtype=F64, amplitude=1.0, kind="seam2"):
    """Model with every parameter perturbed, so the zero-initialised density head is active.

    ``moment_gain`` (not a model option) multiplies the dipole and quadrupole coefficients of the density
    head; ``amplitude`` scales the perturbation (0: the model as constructed).
    """
    cfg = dict(cfg)
    gain = cfg.pop("moment_gain", 1.0)
    amplitude = cfg.pop("amplitude", amplitude)
    torch.manual_seed(seed)
    m = build(kind, cfg, shift=0.0, scale=1.0, dtype=dtype)
    with torch.no_grad():
        for name, p in m.named_parameters():
            p.add_(amplitude * (0.3 * torch.randn_like(p) if name.startswith(("density", "response.weight", "response.bias")) else 0.1 * torch.randn_like(p)))
        if kind == "seam2":
            m.density.weight[2 + 2 * m.K :] *= gain
            m.density.bias[2 + 2 * m.K :] *= gain
    return m.eval().requires_grad_(False)


def call(model, framer, x):
    with torch.enable_grad():
        out = model(framer(x))
    return out["graphs", "energy"].detach(), out["atoms", "forces"].detach().reshape(x.shape), out


def call_response(model, framer, x, field=None):
    """:func:`call` with an optional uniform field [V/Å] ``(B, 3)``; also returns what the induction solver was given.

    The last item is ``(InducedField, F, 1/alpha)`` of the call (detached; atomic units) or ``None`` without induction.
    """
    seen = []
    original = InducedField.dipoles

    def spy(self, drive, stiffness, steps):
        seen.append((self, drive.detach(), stiffness.detach()))
        return original(self, drive, stiffness, steps)

    frame = framer(x)
    if field is not None:
        frame["graphs", "field"] = field
    with mock.patch.object(InducedField, "dipoles", spy), torch.enable_grad():
        out = model(frame)
    return out["graphs", "energy"].detach(), out["atoms", "forces"].detach().reshape(x.shape), out, seen[0] if seen else None


def response_matrix(induced: InducedField, stiffness: torch.Tensor) -> torch.Tensor:
    """The Hessian ``A`` of the induction functional ``(B, 3n, 3n)`` from the model's own pair product, column by column."""
    B, n = stiffness.shape
    unit = torch.eye(3 * n, dtype=stiffness.dtype).reshape(3 * n, 1, n, 3).expand(-1, B, -1, -1)
    with torch.no_grad():
        cols = torch.stack([induced.coupling(v).reshape(B, 3 * n) for v in unit], dim=-1)
    return cols + torch.diag_embed(stiffness.repeat_interleave(3, dim=1))


def point_field(r, xs, q, mu, th):
    """Field [atomic units] at the points ``r`` ``(m, 3)`` of point charges, dipoles and traceless second moments at ``xs``."""

    def phi(rr):
        dv = rr[None, :] - xs
        dn = dv.norm(dim=-1)
        return (q / dn + (mu * dv).sum(-1) / dn**3 + 1.5 * torch.einsum("ka,kab,kb->k", dv, th, dv) / dn**5).sum()

    return -torch.stack([torch.func.grad(phi)(rr) for rr in r])


def pair_c6(c6a, alpha_a, c6b, alpha_b):
    """``C6_ij`` from ``C6_ii``, ``C6_jj`` and the polarizabilities: Slater-Kirkwood in the form without electron numbers."""
    ra = alpha_b[None, :] / alpha_a[:, None]
    return 2.0 * c6a[:, None] * c6b[None, :] / (ra * c6a[:, None] + c6b[None, :] / ra)


def derivative_tensors(f, R: torch.Tensor):
    """``f``, ``grad f``, ..., fourth derivative tensor of a scalar function of a 3-vector, by nested autograd."""
    d1 = torch.func.jacrev(f)
    d2 = torch.func.jacfwd(d1)
    d3 = torch.func.jacfwd(d2)
    d4 = torch.func.jacfwd(d3)
    return f(R), d1(R), d2(R), d3(R), d4(R)


def bilinear(D, ni, mi, Qi, nj, mj, Qj):
    """``[n_i - m_i.grad + 1/2 Q_i:grad grad][n_j + m_j.grad + 1/2 Q_j:grad grad] F`` from the derivative tensors of ``F``.

    Written from the operator definition with Cartesian derivative tensors: independent of the ``u``-algebra of
    ``MultipoleField`` and of the ladder kernels.
    """
    F0, D1, D2, D3, D4 = D
    e = torch.einsum
    Li0 = ni
    out = Li0 * (nj * F0 + e("a,a->", mj, D1) + 0.5 * e("ab,ab->", Qj, D2))
    out = out - (nj * e("a,a->", mi, D1) + e("a,b,ab->", mi, mj, D2) + 0.5 * e("a,bc,abc->", mi, Qj, D3))
    out = out + 0.5 * (nj * e("ab,ab->", Qi, D2) + e("ab,c,abc->", Qi, mj, D3) + 0.5 * e("ab,cd,abcd->", Qi, Qj, D4))
    return out


def traceless(g, *shape):
    q = torch.randn(*shape, 3, 3, generator=g, dtype=F64)
    q = 0.5 * (q + q.transpose(-1, -2))
    return q - torch.eye(3, dtype=F64) * q.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3.0


ladder = SlaterLadder().to(F64)
ladder32 = SlaterLadder().to(torch.float32)

if not TIMING:
    # ------------------------------------------------------------------ ladders vs seam.py, closed forms and quadrature
    mp.mp.dps = 30

    def ghat(a, k):
        return a**4 / (a * a + k * k) ** 2

    PAIRS = [(2.0, 2.0), (2.0, 2.0 + 1e-9), (2.0, 2.0001), (2.0, 2.01), (2.0, 2.5), (1.9, 3.2), (1.0, 6.0), (0.8, 6.0)]
    RADII = [1e-3, 0.05, 0.2 / BOHR, 0.6, 1.0, 1.0 + 1e-9, 2.0, 3.5, 6.0, 10.0]
    a = torch.tensor([p[0] for p in PAIRS], dtype=F64)[:, None]
    b = torch.tensor([p[1] for p in PAIRS], dtype=F64)[:, None]
    R = torch.tensor(RADII, dtype=F64)[None]
    t1, t2 = slater_pair_derivatives(a, b, R)
    f = ladder.coulomb(a, b, R)
    _, O = slater_pair(a, b, R)
    o = ladder.overlap(a, b, R)
    report("ladder of T, rungs 1 and 2, vs seam.slater_pair_derivatives (T'/R, T'' - T'/R), max rel", max(((f[0] - t1) / t1).abs().max().item(), ((f[1] * R * R - (t2 - t1)) / t2.abs()).abs().max().item()), 1e-11)
    report("ladder of O, rung 0, vs seam.slater_pair, max rel", ((o[0] - O) / O).abs().max().item(), 1e-12)

    # (a) every rung against the textbook closed forms differentiated at 80 digits (they divide by a^2 - b^2)
    mp.mp.dps = 80

    def coulomb_closed(a, b, R):
        if a == b:
            x = a * R
            return (1 - mp.exp(-x) * (1 + 11 * x / 16 + 3 * x**2 / 16 + x**3 / 48)) / R
        A = b**4 * (1 + 2 * a * a / (a * a - b * b) + a * R / 2) / (a * a - b * b) ** 2
        B = a**4 * (1 + 2 * b * b / (b * b - a * a) + b * R / 2) / (a * a - b * b) ** 2
        return (1 - A * mp.exp(-a * R) - B * mp.exp(-b * R)) / R

    def overlap_closed(a, b, R):
        if a == b:
            x = a * R
            return a**3 / (64 * mp.pi) * mp.exp(-x) * (1 + x + x * x / 3)
        d = b * b - a * a
        return a**4 * b**4 / (8 * mp.pi) * ((mp.exp(-a * R) / a + mp.exp(-b * R) / b) / d**2 + 4 * (mp.exp(-b * R) - mp.exp(-a * R)) / (d**3 * R))

    def rungs_ref(F, a, b, R):
        """``f1, f2, R^2 f3, R^4 f4`` from the derivatives of ``F`` at 80 digits."""
        d1, d2, d3, d4 = (mp.diff(lambda r: F(a, b, r), R, n) for n in (1, 2, 3, 4))
        f1 = d1 / R
        f2 = (d2 - d1 / R) / R**2
        f3 = (d3 - 3 * d2 / R + 3 * d1 / R**2) / R**3
        f4 = (d4 - 6 * d3 / R + 15 * d2 / R**2 - 15 * d1 / R**3) / R**4
        return f1, f2, R**2 * f3, R**4 * f4

    NAMES = ("f1", "f2", "R^2 f3", "R^4 f4")
    errT, errO, e32T, e32O = [0.0] * 4, [0.0] * 4, [0.0] * 4, [0.0] * 4
    worst = ["", ""]
    for pa, pb in PAIRS:
        for Rv in RADII + [30.0]:
            am, bm, Rm = mp.mpf(pa), mp.mpf(pb), mp.mpf(Rv)
            rT, rO = rungs_ref(coulomb_closed, am, bm, Rm), rungs_ref(overlap_closed, am, bm, Rm)
            for dt in (F64, torch.float32):
                if dt != F64:  # the float32 kernel sees the float32 arguments
                    a3, b3, R3 = (mp.mpf(float(tensor(v, dt))) for v in (pa, pb, Rv))
                    rT, rO = rungs_ref(coulomb_closed, a3, b3, R3), rungs_ref(overlap_closed, a3, b3, R3)
                lad = ladder if dt == F64 else ladder32
                fT = lad.coulomb(tensor(pa, dt), tensor(pb, dt), tensor(Rv, dt))
                fO = lad.overlap(tensor(pa, dt), tensor(pb, dt), tensor(Rv, dt))[1:]
                # scale: a rung is compared with its own size or, where it passes through zero, with the rung below
                for n in range(4):
                    sT = max(abs(float(rT[n])), 1e-3 * abs(float(rT[min(n, 1)])))
                    sO = max(abs(float(rO[n])), 1e-3 * abs(float(rO[min(n, 1)])), 1e-30)
                    eT, eO = abs(float(fT[n]) - float(rT[n])) / sT, abs(float(fO[n]) - float(rO[n])) / sO
                    if dt == F64:
                        if eT > max(errT):
                            worst[0] = f"{NAMES[n]} a={pa} b={pb} R={Rv:.3g}"
                        if eO > max(errO):
                            worst[1] = f"{NAMES[n]} a={pa} b={pb} R={Rv:.3g}"
                        errT[n], errO[n] = max(errT[n], eT), max(errO[n], eO)
                    elif Rv <= 10.0:
                        e32T[n], e32O[n] = max(e32T[n], eT), max(e32O[n], eO)
    mp.mp.dps = 30
    for n in range(4):
        report(f"ladder of T, {NAMES[n]}, vs closed form differentiated at 80 digits, max rel err (88 points: a=b, a~b, R from 1e-3 to 30 bohr)", errT[n], (1e-11, 1e-10, 1e-9, 1e-8)[n])
    for n in range(4):
        report(f"ladder of O, {NAMES[n]}, same points", errO[n], (1e-11, 1e-10, 1e-9, 1e-8)[n])
    info("worst float64 points", f"T: {worst[0]}; O: {worst[1]}")
    info("same rungs in float32 (R <= 10 bohr), max rel err", "T " + ", ".join(f"{NAMES[n]} {e32T[n]:.1e}" for n in range(4)) + "; O " + ", ".join(f"{NAMES[n]} {e32O[n]:.1e}" for n in range(4)))

    # (b) Fourier quadrature, independent of any closed form: ((1/R) d/dR)^n j0(kR) = (-k/R)^n j_n(kR)
    def sph(n, z):
        return mp.sqrt(mp.pi / (2 * z)) * mp.besselj(n + mp.mpf(1) / 2, z)

    def fourier(n, a, b, R, power):
        """``((1/R) d/dR)^n`` of ``int k^power j0(kR) ghat_a ghat_b dk``."""
        return mp.quadosc(lambda k: k**power * (-k / R) ** n * sph(n, k * R) * ghat(a, k) * ghat(b, k), [0, mp.inf], omega=R)

    mp.mp.dps = 20
    eqT, eqO = 0.0, 0.0
    for pa, pb in ((2.0, 2.0), (1.9, 3.2), (0.8, 6.0)):
        for Rv in (0.6, 2.0, 6.0):
            am, bm, Rm = mp.mpf(pa), mp.mpf(pb), mp.mpf(Rv)
            fT = ladder.coulomb(tensor(pa), tensor(pb), tensor(Rv))
            fO = ladder.overlap(tensor(pa), tensor(pb), tensor(Rv))
            scale = (1, 1, Rv**2, Rv**4)
            for n in range(1, 5):
                ref = 2 / mp.pi * fourier(n, am, bm, Rm, 0) * scale[n - 1]
                eqT = max(eqT, abs(float(fT[n - 1]) - float(ref)) / max(abs(float(ref)), 1e-3 * abs(float(fT[min(n - 1, 1)]))))
            for n in range(0, 4):  # the n = 4 integrand of O decays as k^-3 only: left to (a)
                ref = fourier(n, am, bm, Rm, 2) / (2 * mp.pi**2) * (1, 1, 1, Rv**2)[n]
                eqO = max(eqO, abs(float(fO[n]) - float(ref)) / max(abs(float(ref)), 1e-3 * abs(float(fO[min(n, 2)]))))
    mp.mp.dps = 30
    report("ladder of T, f1..R^4 f4, vs Fourier quadrature with spherical Bessel functions (9 points), max rel err", eqT, 1e-9)
    report("ladder of O, f0..R^2 f3, vs Fourier quadrature (same points), max rel err", eqO, 1e-9)

    # (c) R = 0: limits, self-energy coefficients, bounded for every R
    err = errq = 0.0
    for pa, pb in PAIRS:
        fT = ladder.coulomb(tensor(pa), tensor(pb), tensor(0.0))
        fO = ladder.overlap(tensor(pa), tensor(pb), tensor(0.0))
        am, bm = mp.mpf(pa), mp.mpf(pb)
        # f_n(0) = (2/pi) (-1)^n / (2n+1)!! int k^{2n} ghat ghat dk for T, and with k^{2n+2}/(4 pi) for O
        refs_T = [2 / mp.pi * (-1) ** n / mp.fac2(2 * n + 1) * mp.quad(lambda k: k ** (2 * n) * ghat(am, k) * ghat(bm, k), [0, 1, 4, 16, 64, 256, mp.inf]) for n in (1, 2)]
        refs_O = [(-1) ** n / mp.fac2(2 * n + 1) * mp.quad(lambda k: k ** (2 * n + 2) * ghat(am, k) * ghat(bm, k), [0, 1, 4, 16, 64, 256, mp.inf]) / (2 * mp.pi**2) for n in (0, 1)]
        errq = max(errq, *(abs(float(fT[n]) / float(refs_T[n]) - 1) for n in range(2)), *(abs(float(fO[n]) / float(refs_O[n]) - 1) for n in range(2)))
        err = max(err, abs(float(fT[2])), abs(float(fT[3])), abs(float(fO[3])), abs(float(fO[4])))
    report("ladders at R = 0 (tensor value 0): f1, f2 of T and f0, f1 of O vs quadrature of the Fourier moments, max rel", errq, 1e-12)
    report("R^2 f3 and R^4 f4 of T and O vanish at R = 0, max abs", err, 0.0)
    cq = mp.mpf("2.941")
    dip_ref = mp.quad(lambda k: k * k * ghat(cq, k) ** 2, [0, 1, 4, 16, 64, mp.inf]) / (3 * mp.pi)
    quad_ref = mp.quad(lambda k: k**4 * ghat(cq, k) ** 2, [0, 1, 4, 16, 64, 256, mp.inf]) / (30 * mp.pi)
    report("dipole self-energy coefficient: (1/3 pi) int k^2 ghat^2 dk vs c^3/96, rel (c = 2.941)", abs(float(dip_ref) / (2.941**3 / 96) - 1), 1e-14)
    report("quadrupole self-energy coefficient: (1/30 pi) int k^4 ghat^2 dk vs c^5/960, rel (c = 2.941)", abs(float(quad_ref) / (2.941**5 / 960) - 1), 1e-14)
    fT = ladder.coulomb(tensor(2.941), tensor(2.941), tensor(0.0))
    report("the same from the ladder: -f1(0)/2 vs c^3/96 and f2(0)/4 vs c^5/960, max rel", max(abs(-0.5 * fT[0].item() / (2.941**3 / 96) - 1), abs(0.25 * fT[1].item() / (2.941**5 / 960) - 1)), 1e-13)
    # the angular average behind the 1/30 pi: <(n.Q.n)^2> = (2/15) Q:Q for traceless symmetric Q (Gauss-Legendre x uniform)
    g = torch.Generator().manual_seed(11)
    Qr = traceless(g)
    ct, wt = (torch.tensor(v, dtype=F64) for v in np.polynomial.legendre.leggauss(16))
    ph = torch.arange(32, dtype=F64) * (2 * math.pi / 32)
    st = (1 - ct * ct).sqrt()
    nv = torch.stack([st[:, None] * torch.cos(ph), st[:, None] * torch.sin(ph), ct[:, None].expand(-1, 32)], -1)
    avg = (wt[:, None] * torch.einsum("tpa,ab,tpb->tp", nv, Qr, nv) ** 2).sum() / (2 * 32)
    report("angular average <(n.Q.n)^2> vs (2/15) Q:Q, rel", abs(avg.item() / (2 / 15 * Qr.square().sum().item()) - 1), 1e-13)
    Rg = torch.logspace(-8, 2.3, 2001, dtype=F64)
    finite = True
    for pa, pb in PAIRS:
        for dt in (F64, torch.float32):
            lad = ladder if dt == F64 else ladder32
            av, bv, Rq = tensor(pa, dt).requires_grad_(True), tensor(pb, dt).requires_grad_(True), Rg.to(dt).requires_grad_(True)
            vals = (*lad.coulomb(av, bv, Rq), *lad.overlap(av, bv, Rq))
            grads = torch.autograd.grad(sum(v.sum() for v in vals), (av, bv, Rq))
            finite = finite and all(torch.isfinite(v).all().item() for v in (*vals, *grads))
    report("all rungs and their gradients finite for R in [1e-8, 200] bohr, float64 and float32 (0 = yes)", 0.0 if finite else float("inf"), 0.0)

    # ------------------------------------------------------------------ contraction vs nested autograd of the scalar kernels
    # Two atoms with cores, two spherical clouds and a multipolar cloud each. Reference: the operator definition applied
    # to seam.py's scalar V, T, O by four nested automatic differentiations (no ladder, no u-algebra).
    g = torch.Generator().manual_seed(3)
    errE = errS = 0.0
    for trial in range(12):
        zq = torch.tensor([[1.0, 6.0], [4.0, 6.0], [6.0, 1.0]], dtype=F64)[trial % 3]
        bq = 0.8 + 4.0 * torch.rand(1, 2, 2, generator=g, dtype=F64)
        cq2 = 0.8 + 4.0 * torch.rand(1, 2, generator=g, dtype=F64)
        if trial % 4 == 0:
            cq2[0, 1] = cq2[0, 0]  # equal multipole exponents
        pq = zq[:, None] * torch.tensor([0.8, 0.2], dtype=F64) * (1 + 0.4 * (torch.rand(1, 2, 2, generator=g, dtype=F64) - 0.5))
        mq, tq = torch.randn(1, 2, 3, generator=g, dtype=F64), traceless(g, 1, 2)
        Rvec = torch.randn(3, generator=g, dtype=F64)
        Rvec = Rvec / Rvec.norm() * (0.7, 1.5, 2.5, 4.0)[trial % 4]
        lam = tensor(0.96 if trial % 2 else 1.1)
        yy = torch.stack([torch.zeros(3, dtype=F64), Rvec])[None]
        fq = MultipoleField(yy[:, None] - yy[:, :, None], zq, bq, cq2, ladder, rank=2, coulomb=True, soften=lam)
        model_e = fq.multipole_energy(pq, mq, tq) - (cq2**3 / 96 * mq.square().sum(-1) + cq2**5 / 960 * tq.square().sum((-1, -2))).sum(-1)
        model_s = fq.overlap_matrix(pq, mq, tq)[0, 0, 1]
        zero3, zero33 = torch.zeros(3, dtype=F64), torch.zeros(3, 3, dtype=F64)
        ref_e = ref_s = 0.0
        # multipole-multipole (charge densities carry mu, Q; the electron clouds -mu, -Q)
        D = derivative_tensors(lambda r: slater_pair(cq2[0, 0], cq2[0, 1], r.norm())[0], Rvec)
        ref_e = ref_e + bilinear(D, 0.0, mq[0, 0], tq[0, 0], 0.0, mq[0, 1], tq[0, 1])
        D = derivative_tensors(lambda r: slater_pair(lam * cq2[0, 0], lam * cq2[0, 1], r.norm())[1], Rvec)
        ref_s = ref_s + bilinear(D, 0.0, -mq[0, 0], -tq[0, 0], 0.0, -mq[0, 1], -tq[0, 1])
        for i, j, sign in ((0, 1, 1.0), (1, 0, -1.0)):  # multipole of i with core and clouds of j; R = x_j - x_i
            D = derivative_tensors(lambda r: slater_potential(cq2[0, i], r.norm())[0], sign * Rvec)
            ref_e = ref_e + bilinear(D, 0.0, mq[0, i], tq[0, i], zq[j], zero3, zero33)
            for l in range(2):
                D = derivative_tensors(lambda r: slater_pair(cq2[0, i], bq[0, j, l], r.norm())[0], sign * Rvec)
                ref_e = ref_e + bilinear(D, 0.0, mq[0, i], tq[0, i], -pq[0, j, l], zero3, zero33)
                D = derivative_tensors(lambda r: slater_pair(lam * cq2[0, i], lam * bq[0, j, l], r.norm())[1], sign * Rvec)
                ref_s = ref_s + bilinear(D, 0.0, -mq[0, i], -tq[0, i], pq[0, j, l], zero3, zero33)
        for k in range(2):
            for l in range(2):
                ref_s = ref_s + pq[0, 0, k] * pq[0, 1, l] * slater_pair(lam * bq[0, 0, k], lam * bq[0, 1, l], Rvec.norm())[1]
        errE = max(errE, abs(model_e.item() - ref_e.item()) / abs(ref_e.item()))
        errS = max(errS, abs(model_s.item() - ref_s.item()) / abs(ref_s.item()))
    report("multipole energy of two atoms (cloud-core, cloud-cloud, dipole/quadrupole pairs) vs nested autograd of seam's V and T, 12 random pairs, R = 0.7..4 bohr, rel", errE, 1e-9)
    report("softened overlap S_ij of two atoms (s, dipolar, quadrupolar parts) vs nested autograd of seam's O, same pairs, rel", errS, 1e-9)

    # ------------------------------------------------------------------ multipoles as limits of displaced Slater charges (self-energy included)
    # Atom i gets probe clouds of exponent c_i: charge +-|mu|/(2h) at x_i +- h mu/|mu| and, for each eigenvector e_a
    # of Q_i with eigenvalue q_a, charge q_a/(2 h^2) at x_i +- h e_a (the central weight -sum_a q_a/h^2 is zero for a
    # traceless Q). The plain charge energy of cores, clouds and probes must tend to charge + multipole energy with
    # the on-site terms c^3 mu^2/96 + c^5 Q:Q/960; the overlap of the probe system summed over the probes of two atoms
    # must tend to S_ij. A six-step Richardson extrapolation removes h^2 .. h^6.
    g = torch.Generator().manual_seed(5)
    d1 = load("dev", 1, "cpu", F64)
    z1 = d1["z"]
    n1 = z1.numel()
    zv1 = torch.tensor([0, 1, 0, 0, 0, 0, 4, 0, 6], dtype=F64)[z1]
    xb = d1["x"][:2] / BOHR
    bb = 0.8 + 3.2 * torch.rand(2, n1, 2, generator=g, dtype=F64)
    cc = 0.8 + 3.2 * torch.rand(2, n1, generator=g, dtype=F64)
    pp = zv1[:, None] * torch.tensor([0.8, 0.2], dtype=F64) * (1 + 0.2 * (torch.rand(2, n1, 2, generator=g, dtype=F64) - 0.5))
    mm = 0.5 * torch.randn(2, n1, 3, generator=g, dtype=F64)
    tt = 0.5 * traceless(g, 2, n1)
    lam = tensor(0.96)
    full = MultipoleField(xb[:, None] - xb[:, :, None], zv1, bb, cc, ladder, rank=2, coulomb=True, soften=lam)
    multipole = full.multipole_energy(pp, mm, tt)
    target = full.charge_energy(pp) + multipole
    target_s = full.overlap_matrix(pp, mm, tt)
    evals, evecs = torch.linalg.eigh(tt)  # (2, n, 3), columns are eigenvectors

    def probes(h, scale):
        """Charge energy (``scale = 1``) or atom-pair overlap matrix (exponents times ``scale``) of the probe system."""
        norm = mm.norm(dim=-1, keepdim=True)
        pos, amount = [xb, xb + h * mm / norm, xb - h * mm / norm], [None, -norm / (2 * h), norm / (2 * h)]
        for a_ in range(3):
            for sgn in (1.0, -1.0):
                pos.append(xb + sgn * h * evecs[..., a_])
                amount.append(-evals[..., a_ : a_ + 1] / (2 * h * h))  # population = -charge
        xs = torch.cat(pos, dim=1)
        bs = torch.cat([bb] + [cc[..., None].expand(-1, -1, 2)] * 8, dim=1) * scale
        pops = torch.cat([pp] + [torch.cat([v, torch.zeros_like(v)], dim=-1) for v in amount[1:]], dim=1)
        fld = SlaterField(xs[:, None] - xs[:, :, None], torch.cat([zv1, torch.zeros(8 * n1, dtype=F64)]), bs)
        if scale == 1.0:
            return fld.charge_energy(pops)
        return fld.overlap(pops).reshape(2, 9, n1, 9, n1).sum((1, 3))  # probes back onto their atoms

    def richardson(fn, h):
        """Extrapolation of ``fn(h) = E0 + a h^2 + b h^3 + ... + e h^6`` from six steps (odd powers: ``T`` has an ``R^7`` term).

        The probe populations grow as ``1/h^2``, so the round-off of the kernels is amplified by ``1/h^4``: with
        ``h = 0.01`` the comparison stalls at 1e-5, which is why the steps are large and the extrapolation is long.
        """
        steps = torch.tensor([1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=F64)
        rhs = torch.tensor([1.0, 0, 0, 0, 0, 0], dtype=F64)
        weights = torch.linalg.solve(torch.stack([steps**p for p in (0, 2, 3, 4, 5, 6)]), rhs)
        return sum(w * fn(k * h) for w, k in zip(weights, steps.tolist()))

    h = 0.04
    rich = richardson(lambda t: probes(t, 1.0), h)
    report("multipole energy (charge-multipole, multipole-multipole, on-site) vs displaced Slater charges, h -> 0 by Richardson, rel", ((rich - target) / multipole).abs().max().item(), 1e-6)
    info("sizes there [Hartree]", f"multipole energy {multipole.abs().max().item():.3f}, of which on-site dipole {(cc**3 / 96 * mm.square().sum(-1)).sum(-1).max().item():.3f}, quadrupole {(cc**5 / 960 * tt.square().sum((-1, -2))).sum(-1).max().item():.3f}")
    rich_s = richardson(lambda t: probes(t, 0.96), h) * (1 - torch.eye(n1, dtype=F64))
    report("softened overlap matrix S_ij (10 atoms) vs the overlap of the displaced-charge system, max |dS| / max |S|", ((rich_s - target_s).abs().max() / target_s.abs().max()).item(), 1e-6)
    info("atom pairs with S_ij < 0 in that random-moment system (moments 0.5 e bohr, 0.5 e bohr^2 rms per component)", f"{(target_s < 0).sum().item() // 2} of {2 * n1 * (n1 - 1) // 2}; most negative {target_s.min().item():.2e}, largest {target_s.max().item():.2e} bohr^-3")

    # forces of the multipole energy and of the overlap at fixed N, mu, Q: autograd through the kernels vs finite differences
    xl = xb.clone().requires_grad_(True)

    def both(xx):
        fld = MultipoleField(xx[:, None] - xx[:, :, None], zv1, bb, cc, ladder, rank=2, coulomb=True, soften=lam)
        return fld.multipole_energy(pp, mm, tt) + fld.overlap_matrix(pp, mm, tt).sum((1, 2))

    gx = torch.autograd.grad(both(xl).sum(), xl)[0]
    uu = torch.randn(xb.shape, generator=g, dtype=F64)
    uu /= uu.flatten(1).norm(dim=1)[:, None, None]
    h = 1e-3
    fd = (8 * (both(xb + h * uu) - both(xb - h * uu)) - (both(xb + 2 * h * uu) - both(xb - 2 * h * uu))) / (12 * h)
    report("multipole energy + overlap at fixed N, mu, Q: position gradient vs 4-point finite difference, rel", ((fd - (gx * uu).sum((1, 2))).abs() / gx.flatten(1).norm(dim=1)).max().item(), 1e-8)

    # the multipole-multipole energy plus the self-energies is the Coulomb energy of the multipolar density: never negative
    posmin = float("inf")
    for squeeze in (1.0, 0.3, 0.05, 1e-3):
        xq = squeeze * xb
        for _ in range(4):
            mr, tr = torch.randn(2, n1, 3, generator=g, dtype=F64), traceless(g, 2, n1)
            cr = 0.8 + 5.2 * torch.rand(2, n1, generator=g, dtype=F64)
            fq = MultipoleField(xq[:, None] - xq[:, :, None], torch.zeros(n1, dtype=F64), bb, cr, ladder, rank=2, coulomb=True, soften=None)
            posmin = min(posmin, (fq.multipole_energy(torch.zeros_like(pp), mr, tr) / (mr.square().sum((1, 2)) + tr.square().sum((1, 2, 3)))).min().item())
    report("multipole-multipole + self energy of 10 random dipoles and quadrupoles is positive, geometries scaled by 1, 0.3, 0.05, 1e-3 (value = -min E/(|mu|^2 + |Q|^2))", -posmin, 0.0)

    # two coincident multipolar clouds of one exponent are one cloud with the summed moments
    yy = torch.tensor([[0.0, 0.0, 0.0], [3e-10, -5e-10, 8e-10]], dtype=F64)[None]
    m2_, t2_ = torch.randn(1, 2, 3, generator=g, dtype=F64), traceless(g, 1, 2)
    ca = 2.941
    same = MultipoleField(yy[:, None] - yy[:, :, None], torch.zeros(2, dtype=F64), torch.full((1, 2, 2), 2.0, dtype=F64), torch.full((1, 2), ca, dtype=F64), ladder, rank=2, coulomb=True, soften=None)
    lim = ca**3 / 96 * m2_.sum(1).square().sum() + ca**5 / 960 * t2_.sum(1).square().sum()
    report("two coincident multipolar clouds: energy vs c^3 |mu_a + mu_b|^2/96 + c^5 |Q_a + Q_b|^2/960, rel", abs(same.multipole_energy(torch.zeros(1, 2, 2, dtype=F64), m2_, t2_).item() / lim.item() - 1), 1e-9)

    # ------------------------------------------------------------------ far field
    def point_interaction(xa, qa, ma, ta, xb_, qb, mb, tb):
        """Interaction of point charges, dipoles and second moments of two atom sets [atomic units], from derivative tensors of 1/R."""
        total = torch.zeros((), dtype=F64)
        for i in range(xa.shape[0]):
            for j in range(xb_.shape[0]):
                D = derivative_tensors(lambda r: 1.0 / r.norm(), xb_[j] - xa[i])
                total = total + bilinear(D, qa[i], ma[i], ta[i], qb[j], mb[j], tb[j])
        return total

    g = torch.Generator().manual_seed(1)
    d = load("dev", 1, "cpu", F64)
    z = d["z"]
    valence = torch.tensor([0, 1, 0, 0, 0, 0, 4, 0, 6], dtype=F64)[z]
    nA = 4
    for shift in (30.0, 60.0):
        x = d["x"][:4].clone()
        x[:, nA:, 0] += shift
        pop = valence * (1 + 0.2 * (torch.rand(4, z.numel(), generator=g, dtype=F64) - 0.5))
        pop = torch.stack([pop * 0.8, pop * 0.2], dim=-1)
        mu = 0.3 * torch.randn(4, z.numel(), 3, generator=g, dtype=F64)
        th = 0.5 * traceless(g, 4, z.numel())
        inter = []
        for _ in range(2):
            b = 0.8 + 5.2 * torch.rand(4, z.numel(), 2, generator=g, dtype=F64)
            c = 0.8 + 5.2 * torch.rand(4, z.numel(), generator=g, dtype=F64)

            def elst(sel):
                xs = x[:, sel] / BOHR
                fld = MultipoleField(xs[:, None, :, :] - xs[:, :, None, :], valence[sel], b[:, sel], c[:, sel], ladder, rank=2, coulomb=True, soften=None)
                return fld.charge_energy(pop[:, sel]) + fld.multipole_energy(pop[:, sel], mu[:, sel], th[:, sel])

            inter.append(elst(slice(None)) - elst(slice(0, nA)) - elst(slice(nA, None)))
        q = valence - pop.sum(-1)
        xs = x / BOHR
        point = torch.stack([point_interaction(xs[k, :nA], q[k, :nA], mu[k, :nA], th[k, :nA], xs[k, nA:], q[k, nA:], mu[k, nA:], th[k, nA:]) for k in range(4)])
        report(f"far field, molecules +{shift:.0f} A: interaction energy change under new exponents at fixed N, mu, Q [Hartree]", (inter[0] - inter[1]).abs().max().item(), 1e-10)
        report(f"far field, +{shift:.0f} A: interaction vs point charges + dipoles + quadrupoles [Hartree]", (inter[0] - point).abs().max().item(), 1e-10)
        dipole_only = torch.stack([point_interaction(xs[k, :nA], q[k, :nA], mu[k, :nA], 0 * th[k, :nA], xs[k, nA:], q[k, nA:], mu[k, nA:], 0 * th[k, nA:]) for k in range(4)])
        info(f"sizes at +{shift:.0f} A [Hartree]", f"interaction {inter[0].abs().max().item():.3e}, of which the quadrupoles carry {(point - dipole_only).abs().max().item():.3e}")

    # ------------------------------------------------------------------ the transfer: two-level term, stationarity, bound
    # (a) D p - 2 t sqrt(p (2 - p)) is minimal at p = 1 - D/sqrt(D^2 + 4 t^2) with value D - sqrt(D^2 + 4 t^2),
    #     the singlet ground state of two electrons on two levels 0 and D coupled by t (3 x 3 configuration matrix)
    err = 0.0
    for D_, t_ in ((0.5, 0.05), (0.25, 0.2), (1.3, 0.6)):
        Hm = torch.tensor([[0.0, math.sqrt(2) * t_, 0.0], [math.sqrt(2) * t_, D_, math.sqrt(2) * t_], [0.0, math.sqrt(2) * t_, 2 * D_]], dtype=F64)
        w_, v_ = torch.linalg.eigh(Hm)
        occ = (v_[1, 0] ** 2 + 2 * v_[2, 0] ** 2).item()
        r_ = math.sqrt(D_ * D_ + 4 * t_ * t_)
        err = max(err, abs(w_[0].item() - (D_ - r_)), abs(occ - (1 - D_ / r_)))
    report("two-level edge: ground-state energy D - sqrt(D^2 + 4t^2) and acceptor occupation 1 - D/sqrt(D^2 + 4t^2) vs diagonalisation, max abs", err, 1e-14)

    # (b) the Newton iteration of Seam2._transfer solves dW/dp = 0 of
    #     W[p] = sum cap_i [D0 p - 2 t sqrt(p (2 - p))] + sum_i v0_i dN_i + 1/2 dN J dN        (gaps far above the floor)
    g = torch.Generator().manual_seed(7)
    probe = randomised({"transfer_steps": 12})
    n6 = 6
    xq = 1.6 * torch.randn(3, n6, 3, generator=g, dtype=F64)
    zq = torch.tensor([1.0, 4.0, 6.0, 1.0, 6.0, 4.0], dtype=F64)
    bq = 1.5 + 2.0 * torch.rand(3, n6, 2, generator=g, dtype=F64)
    fq = SlaterField((xq[:, None] - xq[:, :, None]) / BOHR, zq, bq)
    frac = torch.softmax(torch.randn(3, n6, 2, generator=g, dtype=F64), -1)
    rr = (xq[:, None] - xq[:, :, None]).norm(dim=-1)
    cutq = (1 - (rr / 5.0).clamp(max=1.0) ** 2) ** 3 * fq.mask
    gapq = 1.5 + torch.rand(3, n6, n6, generator=g, dtype=F64)
    tq_ = 0.3 * torch.rand(3, n6, n6, generator=g, dtype=F64)
    tq_ = 0.5 * (tq_ + tq_.transpose(1, 2)) * cutq
    level0 = (frac * (-0.5 * zq[:, None] * bq + torch.einsum("bikl,bil->bik", fq.T0, zq[:, None] * frac))).sum(-1) + 0.1 * torch.randn(3, n6, generator=g, dtype=F64)
    dn, donated, e_hop, resid = probe._transfer(fq, frac, zq, cutq, gapq, tq_, level0)
    Jq = cutq / fq.R - cutq * torch.einsum("bik,bijkl,bjl->bij", frac, fq.tau, frac) + torch.diag_embed(torch.einsum("bik,bikl,bil->bi", frac, fq.T0, frac))
    v0 = (frac * fq.potential(zq[:, None] * frac, torch.zeros(3, n6, dtype=F64), cutq)).sum(-1) - level0
    rmax = (probe.gap_min**2 + 4 * tq_**2).sqrt()
    capq = (1 + ((4 * tq_**2 / (rmax * (rmax + probe.gap_min))).sum(-1) / (0.9 * zq)) ** 4) ** -0.25

    def functional(p):
        sent = capq[:, :, None] * p
        s = sent.sum(1) - sent.sum(2)
        edge = capq[:, :, None] * (gapq * p - 2 * tq_ * (p * (2 - p)).clamp(min=0).sqrt())
        return edge.sum((1, 2)) + (v0 * s).sum(-1) + 0.5 * torch.einsum("bi,bij,bj->b", s, Jq, s), s

    vq = v0 + torch.einsum("bij,bj->bi", Jq, dn)
    Dq = gapq + vq[:, None, :] - vq[:, :, None]
    rq = (Dq**2 + 4 * tq_**2).sqrt()
    p_star = (4 * tq_**2 / (rq * (rq + Dq))).requires_grad_(True)  # = 1 - D/r
    W, s_star = functional(p_star)
    grad = torch.autograd.grad(W.sum(), p_star)[0]
    live = tq_ > 1e-3
    report("transfer, 12 Newton steps, gaps 1.5-2.5 Hartree: |dW/dp| on the live edges of 3 random 6-atom systems [Hartree]", grad[live].abs().max().item(), 1e-9)
    report("same: dN returned vs dN(p) of the stationary point [e], and residual returned [e]", max((s_star - dn).abs().max().item(), resid.max().item()), 1e-10)
    hop_ref = (capq[:, :, None] * (gapq * p_star - 2 * tq_ * (p_star * (2 - p_star)).sqrt())).sum((1, 2))
    report("same: E_hop returned (form D0 p - 4t^2/r) vs sum cap [D0 p - 2 t sqrt(p (2 - p))] [Hartree]", (hop_ref.detach() - e_hop).abs().max().item(), 1e-9)
    info("moved charge there", f"max |dN| {dn.abs().max().item():.3f} e, largest p {p_star.max().item():.3f}, smallest shifted gap {Dq[live].min().item():.2f} Hartree (floor 0.25)")
    pert = 1e-3 * torch.randn(p_star.shape, generator=g, dtype=F64) * live
    report("same: W(p* + dp) - W(p*) >= 0 for a random admissible dp (value = -min [Hartree])", -(functional((p_star.detach() + pert).clamp(min=0))[0] - W.detach()).min().item(), 0.0)

    # ------------------------------------------------------------------ induced dipoles: kernels, positivity, solver, dispersion
    # (a) field of the permanent density at an induced cloud, and the tensor between two induced clouds, against the
    #     operator definition applied to seam.py's scalar V and T by nested automatic differentiation
    g = torch.Generator().manual_seed(13)
    errF = errT = errD = 0.0
    for trial in range(12):
        zq = torch.tensor([[1.0, 6.0], [4.0, 6.0], [6.0, 1.0]], dtype=F64)[trial % 3]
        bq = 0.8 + 4.0 * torch.rand(1, 2, 2, generator=g, dtype=F64)
        cq2 = 0.8 + 4.0 * torch.rand(1, 2, generator=g, dtype=F64)
        aq = 0.4 + 2.0 * torch.rand(1, 2, generator=g, dtype=F64)
        if trial % 4 == 0:
            aq[0, 1] = aq[0, 0]
        if trial % 4 == 1:
            aq[0, 0] = cq2[0, 1]  # induced cloud of one atom and multipolar cloud of the other: one exponent
        pq = zq[:, None] * torch.tensor([0.8, 0.2], dtype=F64) * (1 + 0.4 * (torch.rand(1, 2, 2, generator=g, dtype=F64) - 0.5))
        mq, tq = torch.randn(1, 2, 3, generator=g, dtype=F64), traceless(g, 1, 2)
        ip = torch.randn(1, 2, 3, generator=g, dtype=F64)
        Rvec = torch.randn(3, generator=g, dtype=F64)
        Rvec = Rvec / Rvec.norm() * (0.7, 1.5, 2.5, 4.0)[trial % 4]
        yy = torch.stack([torch.zeros(3, dtype=F64), Rvec])[None]
        zero3, zero33 = torch.zeros(3, dtype=F64), torch.zeros(3, 3, dtype=F64)
        for rank in (2, 1):
            fq = MultipoleField(yy[:, None] - yy[:, :, None], zq, bq, cq2, ladder, rank=rank, coulomb=True, soften=None)
            iq = InducedField(fq, aq, ladder, permanent=True)
            th_r = tq if rank == 2 else None
            model_f = -(ip * iq.permanent_field(pq, mq, th_r)).sum()
            ref_f = 0.0
            for i, j, sign in ((0, 1, 1.0), (1, 0, -1.0)):
                D = derivative_tensors(lambda r: slater_potential(aq[0, i], r.norm())[0], sign * Rvec)
                ref_f = ref_f + bilinear(D, 0.0, ip[0, i], zero33, zq[j], zero3, zero33)
                for l in range(2):
                    D = derivative_tensors(lambda r: slater_pair(aq[0, i], bq[0, j, l], r.norm())[0], sign * Rvec)
                    ref_f = ref_f + bilinear(D, 0.0, ip[0, i], zero33, -pq[0, j, l], zero3, zero33)
                D = derivative_tensors(lambda r: slater_pair(aq[0, i], cq2[0, j], r.norm())[0], sign * Rvec)
                ref_f = ref_f + bilinear(D, 0.0, ip[0, i], zero33, 0.0, mq[0, j], tq[0, j] if rank == 2 else zero33)
            errF = max(errF, abs(model_f.item() - ref_f.item()) / abs(ref_f.item()))
        D = derivative_tensors(lambda r: slater_pair(aq[0, 0], aq[0, 1], r.norm())[0], Rvec)
        ref_t = bilinear(D, 0.0, ip[0, 0], zero33, 0.0, ip[0, 1], zero33)
        model_t = (ip[0, 0] * iq.coupling(ip)[0, 0]).sum()
        errT = max(errT, abs(model_t.item() - ref_t.item()) / abs(ref_t.item()), abs((ip * iq.coupling(ip)).sum().item() - 2 * ref_t.item()) / abs(ref_t.item()))
        tensor33 = -D[2]  # p_i . T . p_j = -p_i . (grad grad T) . p_j
        errD = max(errD, abs(iq.dispersion()[0, 0, 1].item() / (tensor33.square().sum().item() / 6.0) - 1))
    report("induction: -p_i . F_i (core, clouds, dipole, quadrupole of j at the induced cloud of i; ranks 1 and 2) vs nested autograd of seam's V and T, 12 random pairs, rel", errF, 1e-9)
    report("induction: p_i . T_ij . p_j of two induced clouds vs nested autograd of T(R; a_i, a_j), and T_ij = T_ji^T, same pairs, rel", errT, 1e-9)
    report("dispersion: D_ij vs tr[(grad grad T)^2]/6 from the nested-autograd Hessian of T(R; a_i, a_j), same pairs, rel", errD, 1e-9)

    # (b) limits of D: 1/R^6 far away, a^6 b^6/(72 (a+b)^6) at R = 0, and the range of f6 = R^6 D
    g = torch.Generator().manual_seed(17)
    e_far = e_zero = 0.0
    f6max, f6min, mono = 0.0, float("inf"), 0.0
    Rgrid = torch.cat([torch.tensor([1e-9], dtype=F64), torch.linspace(0.02, 60.0, 3000, dtype=F64)])
    for pa, pb in ((0.807, 0.807), (0.807, 1.235), (1.1, 1.235), (0.4, 0.4), (0.4, 2.5), (2.5, 2.5)):
        yy = torch.zeros(Rgrid.numel(), 2, 3, dtype=F64)
        yy[:, 1, 0] = Rgrid
        fq = MultipoleField(yy[:, None] - yy[:, :, None], torch.zeros(2, dtype=F64), torch.full((1, 2, 1), 2.0, dtype=F64), None, ladder, rank=1, coulomb=False, soften=None)
        Dg = InducedField(fq, torch.tensor([[pa, pb]], dtype=F64).expand(Rgrid.numel(), -1), ladder, permanent=False).dispersion()[:, 0, 1]
        f6 = Dg * Rgrid**6
        e_far = max(e_far, abs(f6[-1].item() - 1))
        e_zero = max(e_zero, abs(Dg[0].item() / (pa**6 * pb**6 / (72 * (pa + pb) ** 6)) - 1))
        f6max, f6min = max(f6max, f6.max().item()), min(f6min, Dg.min().item())
        mono = max(mono, (Dg[1:] - Dg[:-1]).max().item() / Dg[0].item())
    report("dispersion: f6 = R^6 D at R = 60 bohr, |f6 - 1| (6 exponent pairs, a from 0.4 to 2.5; the largest is e^{-aR} R^3 at a = 0.4)", e_far, 1e-5)
    report("dispersion: D(R = 1e-9 bohr) vs a^6 b^6/(72 (a+b)^6), rel", e_zero, 1e-9)
    report("dispersion: D decreases monotonically from D(0) on 3001 points of [0, 60] bohr (value = largest increase between neighbours / D(0))", mono, 0.0)
    report("dispersion: the damping never overshoots, f6 = R^6 D <= 1 on that grid (value = max f6 - 1)", f6max - 1.0, 1e-12)
    report("dispersion: D > 0 on that grid (value = -min D)", -f6min, 0.0)

    # (c) derivation: exact zero-point energy of two isotropic oscillators coupled through the damped tensor vs -C6 D
    #     (dipole p = sqrt(alpha) w xi in mass-weighted coordinates; dynamical matrix [[w_i^2, k T], [k T^T, w_j^2]],
    #     k = sqrt(alpha_i alpha_j) w_i w_j), in the weak-coupling limit and at the real polarizabilities
    err_weak, strong_ratio = 0.0, []
    for (pa, al_a, n_a), (pb, al_b, n_b), Rv in (((0.807, 8.6959, 2.49), (0.807, 8.6959, 2.49), 2.9), ((0.807, 8.6959, 2.49), (1.1, 5.7494, 3.15), 2.3), ((1.235, 2.7927, 0.8), (1.1, 5.7494, 3.15), 1.8), ((1.235, 2.7927, 0.8), (0.807, 8.6959, 2.49), 6.0)):
        yy = torch.tensor([[0.0, 0.0, 0.0], [0.3 * Rv, -0.5 * Rv, math.sqrt(1 - 0.09 - 0.25) * Rv]], dtype=F64)[None]
        fq = MultipoleField(yy[:, None] - yy[:, :, None], torch.zeros(2, dtype=F64), torch.full((1, 2, 1), 2.0, dtype=F64), None, ladder, rank=1, coulomb=False, soften=None)
        iq = InducedField(fq, torch.tensor([[pa, pb]], dtype=F64), ladder, permanent=False)
        T6 = response_matrix(iq, torch.zeros(1, 2, dtype=F64))[0]
        Tab = T6[:3, 3:]
        Dij = iq.dispersion()[0, 0, 1].item()
        for scale in (1e-3, 1.0):
            aa, ab = scale * al_a, scale * al_b
            wa, wb = math.sqrt(n_a / aa), math.sqrt(n_b / ab)
            k = math.sqrt(aa * ab) * wa * wb
            M = torch.zeros(6, 6, dtype=F64)
            M[:3, :3], M[3:, 3:] = wa * wa * torch.eye(3, dtype=F64), wb * wb * torch.eye(3, dtype=F64)
            M[:3, 3:], M[3:, :3] = k * Tab, k * Tab.T
            # zero-point shift 1/2 sum sqrt(lambda) - 3/2 (w_i + w_j), the square roots at 40 digits
            lam_ = torch.linalg.eigvalsh(M)
            mp.mp.dps = 40
            exact = sum(mp.sqrt(mp.mpf(v)) for v in lam_.tolist()) / 2 - mp.mpf(3) / 2 * (mp.mpf(wa) + mp.mpf(wb))
            mp.mp.dps = 30
            c6 = 1.5 * aa * ab / (math.sqrt(aa / n_a) + math.sqrt(ab / n_b))
            ratio = float(exact) / (-c6 * Dij)
            if scale < 1:
                err_weak = max(err_weak, abs(ratio - 1))
            else:
                strong_ratio.append(f"R = {Rv} bohr: {ratio:.4f}")
    report("dispersion derivation: exact zero-point energy of two coupled oscillators vs -C6(Slater-Kirkwood) D_ij, polarizabilities x 1e-3 (second order exact), rel", err_weak, 1e-5)
    info("same at the real polarizabilities (C-C, C-O, H-O, H-C at bond-like and contact distances): exact / second order", "; ".join(strong_ratio))

    # (d) positivity: C = diag(a^3/48) + T is the Coulomb self-energy matrix of the induced density, never negative;
    #     with random intrinsic stiffness the conjugate-gradient iterate converges to the dense solution and the
    #     energy gap is 1/2 r.A^-1.r, below 1/2 sum alpha0 r^2
    g = torch.Generator().manual_seed(19)
    low = float("inf")
    e_solve = e_gap = e_bound = e_mono = 0.0
    lines = []
    for squeeze in (1.0, 0.3, 0.05, 1e-3):
        xq = squeeze * xb
        for _ in range(4):
            ar = 0.3 + 2.7 * torch.rand(2, n1, generator=g, dtype=F64)
            fq = MultipoleField(xq[:, None] - xq[:, :, None], zv1, bb, cc, ladder, rank=2, coulomb=True, soften=None)
            iq = InducedField(fq, ar, ladder, permanent=True)
            Cm = response_matrix(iq, ar**3 / 48.0)
            low = min(low, (torch.linalg.eigvalsh(Cm)[:, 0] / (ar**3 / 48.0).amax(-1)).min().item())
            e_solve = max(e_solve, (Cm - Cm.transpose(1, 2)).abs().max().item() / Cm.abs().max().item())
            alpha0 = 1.0 + 19.0 * torch.rand(2, n1, generator=g, dtype=F64)
            stiff = 1.0 / alpha0 + ar**3 / 48.0
            Am = Cm + torch.diag_embed((1.0 / alpha0).repeat_interleave(3, dim=1))
            drive = iq.permanent_field(pp, mm, tt)
            exact = torch.linalg.solve(Am, drive.reshape(2, -1))
            w_min = -0.5 * (exact * drive.reshape(2, -1)).sum(-1)
            previous = None
            row = []
            for steps in (0, 1, 2, 3, 4, 6, 8, 12, 3 * n1 + 6):
                pk, rk = iq.dipoles(drive, stiff, steps)
                wk = -0.5 * (pk * (drive + rk)).sum((1, 2))
                gap = wk - w_min
                gap_ref = 0.5 * (rk.reshape(2, -1) * torch.linalg.solve(Am, rk.reshape(2, -1))).sum(-1)
                bound = 0.5 * (alpha0 * rk.square().sum(-1)).sum(-1)
                if steps <= 8:
                    e_gap = max(e_gap, ((gap - gap_ref).abs() / w_min.abs()).max().item())
                e_bound = max(e_bound, ((gap - bound) / w_min.abs()).max().item(), (-gap / w_min.abs()).max().item())
                if previous is not None:
                    e_mono = max(e_mono, ((wk - previous) / w_min.abs()).max().item())
                previous = wk
                row.append(f"{steps}: {(gap / w_min.abs()).max().item():.1e}")
            e_solve = max(e_solve, ((pk.reshape(2, -1) - exact).abs().max() / exact.abs().max()).item())
            if len(lines) < 4 and _ == 0:
                lines.append(f"geometry x {squeeze:g}: " + ", ".join(row))
    report("induction: C = diag(a^3/48) + T of 10 induced clouds is positive semidefinite, geometries scaled by 1, 0.3, 0.05, 1e-3, a in [0.3, 3] (value = -min eig / max diagonal)", -low, 1e-12)
    report("induction: conjugate gradient with 3n + 6 steps vs dense solve (and asymmetry of A), alpha0 in [1, 20] bohr^3, same geometries, rel", e_solve, 1e-10)
    report("induction: W[p_k] - min W vs 1/2 r.A^-1.r for k = 0..8 steps, relative to |min W|", e_gap, 1e-12)
    report("induction: 0 <= W[p_k] - min W <= 1/2 sum alpha0 |r|^2 at every step count (value = largest violation / |min W|)", e_bound, 1e-13)
    report("induction: W[p_k] does not increase with the step count (value = largest increase / |min W|)", e_mono, 1e-13)
    for line in lines:
        info("induction: (W[p_k] - min W)/|min W| against the step count, random alpha0 up to 20 bohr^3", line)

    # (e) the point field used for the asymptotes below against the derivative-tensor form of the far-field check
    g = torch.Generator().manual_seed(23)
    xs_ = torch.randn(5, 3, generator=g, dtype=F64) + torch.tensor([9.0, 0.0, 0.0], dtype=F64)
    qs_, ms_, ts_ = torch.randn(5, generator=g, dtype=F64), torch.randn(5, 3, generator=g, dtype=F64), traceless(g, 5)
    rs_ = torch.randn(1, 3, generator=g, dtype=F64)
    probe_m = torch.randn(1, 3, generator=g, dtype=F64)
    ref = point_interaction(rs_, torch.zeros(1, dtype=F64), probe_m, torch.zeros(1, 3, 3, dtype=F64), xs_, qs_, ms_, ts_)
    report("point field of charges, dipoles and second moments: -m . F vs the derivative-tensor interaction of a probe dipole, rel", abs((-(probe_m * point_field(rs_, xs_, qs_, ms_, ts_)).sum() / ref).item() - 1), 1e-12)

    # ------------------------------------------------------------------ model
    CONFIGS = {
        "default": {},
        "no-transfer": {"transfer": False},
        "closed-form-transfer": {"transfer_steps": 0},
        "one-cloud-roles-tied": {"clouds": 1, "roles": True, "tie_multipole": True, "transfer_steps": 2},
        "dipoles-only": {"multipoles": 1},
        "saturated-moments": {"moment_gain": 30.0},  # raw moments far above mu_max, q_max: the tanh bounds are active
        "untrained": {"amplitude": 0.0},  # density head exactly zero: raw moments exactly 0, the series branch of tanh(s)/s
        # induction and dispersion (off in everything above)
        "both-on": {"induction": True, "dispersion": True},
        "induction": {"induction": True},
        "dispersion-only": {"dispersion": True, "electrostatics": False},  # network + exchange + dispersion
        "both-on-dipoles-direct": {"induction": True, "dispersion": True, "multipoles": 1, "induction_steps": 0},
        "both-on-bare": {"induction": True, "dispersion": True, "multipoles": 0, "transfer": False, "induction_steps": 1},
        "both-on-saturated-roles": {"induction": True, "dispersion": True, "moment_gain": 30.0, "roles": True, "clouds": 1},
        "both-on-untrained": {"induction": True, "dispersion": True, "amplitude": 0.0},
    }
    BOTH = CONFIGS["both-on"]
    info("parameters", f"seam2 default {sum(p.numel() for p in build('seam2', {}, shift=0.0, scale=1.0, dtype=F64).parameters())}, seam default {sum(p.numel() for p in build('seam', {}, shift=0.0, scale=1.0, dtype=F64).parameters())}")
    gen = torch.Generator().manual_seed(2)
    for cname, cfg in CONFIGS.items():
        model = randomised(cfg)
        worst = dict(fd=0.0, rot=0.0, rotF=0.0, tr=0.0, trF=0.0, perm=0.0, permF=0.0, net=0.0, charge=0.0, sep=0.0, mol=0.0, atomq=0.0, gross=0.0, resid=0.0)
        ind_res = ind_bound = asym_ind = asym_disp = 0.0
        # the separation check needs the minimum of the induction functional, not the default number of steps
        tight = randomised({**cfg, "induction_steps": 40}) if model.induction else model
        popmin, raw, mumax, qmax, contact = float("inf"), 0.0, 0.0, 0.0, 0.0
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
            worst["charge"] = max(worst["charge"], q.sum(1).abs().max().item())
            contact = max(contact, q[:, :nA].sum(1).abs().max().item())
            popmin = min(popmin, ((model.valence[framer.z] - q) / model.valence[framer.z]).min().item())
            if model.transfer and model.transfer_steps > 0:
                worst["resid"] = max(worst["resid"], out["graphs", "transfer_residual"].max().item())
            if model.induction:
                ind_res, ind_bound = max(ind_res, out["graphs", "induction_residual"].max().item()), max(ind_bound, out["graphs", "induction_bound"].max().item())
            if model.multipoles > 0:
                mumax = max(mumax, out["atoms", "dipole"].norm(dim=-1).max().item())
            if model.multipoles > 1:
                qmax = max(qmax, out["atoms", "quadrupole"].flatten(1).norm(dim=-1).max().item())
                tq2 = out["atoms", "quadrupole"]
                worst["net"] = max(worst["net"], tq2.diagonal(dim1=-2, dim2=-1).sum(-1).abs().max().item(), (tq2 - tq2.transpose(-1, -2)).abs().max().item())
            u = torch.randn(x.shape, generator=gen, dtype=F64)
            u /= u.flatten(1).norm(dim=1)[:, None, None]
            h = 1e-3
            E = lambda t: call(model, framer, x + t * u)[0]  # noqa: E731
            fd = -(8 * (E(h) - E(-h)) - (E(2 * h) - E(-2 * h))) / (12 * h)
            worst["fd"] = max(worst["fd"], ((fd - (f * u).sum((1, 2))).abs() / f.flatten(1).norm(dim=1)).max().item())
            qm, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=F64))
            qm = qm * torch.sign(torch.linalg.det(qm))
            er, fr, _ = call(model, framer, x @ qm.T)
            et, ft, _ = call(model, framer, x + torch.tensor([3.0, -2.0, 1.0], dtype=F64))
            perm = torch.arange(n)
            perm[2], perm[3] = 3, 2  # two H of the first molecule: same element and role
            ep, fp, _ = call(model, framer, x[:, perm])
            fs = f.abs().max().item()
            worst["rot"] = max(worst["rot"], (er - e).abs().max().item())
            worst["rotF"] = max(worst["rotF"], (fr - f @ qm.T).abs().max().item() / fs)
            worst["tr"] = max(worst["tr"], (et - e).abs().max().item())
            worst["trF"] = max(worst["trF"], (ft - f).abs().max().item() / fs)
            worst["perm"] = max(worst["perm"], (ep - e).abs().max().item())
            worst["permF"] = max(worst["permF"], (fp - f[:, perm]).abs().max().item() / fs)
            worst["net"] = max(worst["net"], f.sum(1).abs().max().item() / fs)
            # separation: second molecule moved 60 A away; the monomers as their own frames (no fragment ids anywhere)
            xs = x.clone()
            xs[:, nA:, 0] += 60.0
            eab, _, oab = call(tight, framer, xs)
            fa, fb = Framer(framer.z[:nA]), Framer(framer.z[nA:])
            ea, _, oa, ca = call_response(tight, fa, xs[:, :nA])
            eb, _, ob, cb = call_response(tight, fb, xs[:, nA:])
            point = torch.zeros_like(eab)
            qab = oab["atoms", "charge"].reshape(-1, n)
            qa, qb = oa["atoms", "charge"].reshape(-1, nA), ob["atoms", "charge"].reshape(-1, n - nA)
            worst["mol"] = max(worst["mol"], qab[:, :nA].sum(1).abs().max().item(), qab[:, nA:].sum(1).abs().max().item())
            worst["atomq"] = max(worst["atomq"], (qab - torch.cat([qa, qb], 1)).abs().max().item())
            if model.transfer:
                gab = oab["atoms", "donated"].reshape(-1, n)
                worst["gross"] = max(worst["gross"], (gab - torch.cat([oa["atoms", "donated"].reshape(-1, nA), ob["atoms", "donated"].reshape(-1, n - nA)], 1)).abs().max().item())
            if model.electrostatics:
                zero_m, zero_t = torch.zeros(x.shape[0], n, 3, dtype=F64), torch.zeros(x.shape[0], n, 3, 3, dtype=F64)
                ma = torch.cat([oa["atoms", "dipole"].reshape(-1, nA, 3), ob["atoms", "dipole"].reshape(-1, n - nA, 3)], 1) / BOHR if model.multipoles > 0 else zero_m
                ta = torch.cat([oa["atoms", "quadrupole"].reshape(-1, nA, 3, 3), ob["atoms", "quadrupole"].reshape(-1, n - nA, 3, 3)], 1) / BOHR**2 if model.multipoles > 1 else zero_t
                if model.induction:  # the static moments of a molecule include its own induced dipoles
                    ma = ma + torch.cat([oa["atoms", "induced_dipole"].reshape(-1, nA, 3), ob["atoms", "induced_dipole"].reshape(-1, n - nA, 3)], 1) / BOHR
                qq, ma, ta = torch.cat([qa, qb], 1).detach(), ma.detach(), ta.detach()
                xs_b = xs / BOHR
                point = HARTREE * torch.stack([point_interaction(xs_b[k, :nA], qq[k, :nA], ma[k, :nA], ta[k, :nA], xs_b[k, nA:], qq[k, nA:], ma[k, nA:], ta[k, nA:]) for k in range(x.shape[0])])
                if model.induction:
                    # second-order induction: each molecule's response matrix A^-1 (from its own frame) in the field of
                    # the static point moments of the other; the remainder is third order (alpha/R^3 of this)
                    inv_a, inv_b = torch.linalg.inv(response_matrix(ca[0], ca[2])), torch.linalg.inv(response_matrix(cb[0], cb[2]))
                    second = torch.zeros_like(eab)
                    for k in range(x.shape[0]):
                        ga = point_field(xs_b[k, :nA], xs_b[k, nA:], qq[k, nA:], ma[k, nA:], ta[k, nA:]).reshape(-1)
                        gb = point_field(xs_b[k, nA:], xs_b[k, :nA], qq[k, :nA], ma[k, :nA], ta[k, :nA]).reshape(-1)
                        second[k] = -0.5 * HARTREE * (ga @ inv_a[k] @ ga + gb @ inv_b[k] @ gb)
                    asym_ind = max(asym_ind, second.abs().max().item())
                    point = point + second
            if model.dispersion:
                c6all = torch.stack([pair_c6(oa["atoms", "c6"].reshape(-1, nA)[k], oa["atoms", "polarizability"].reshape(-1, nA)[k], ob["atoms", "c6"].reshape(-1, n - nA)[k], ob["atoms", "polarizability"].reshape(-1, n - nA)[k]) for k in range(x.shape[0])])
                london = -(c6all.detach() / (xs[:, :nA, None] - xs[:, None, nA:]).norm(dim=-1) ** 6).sum((1, 2))
                asym_disp = max(asym_disp, london.abs().max().item())
                point = point + london
            raw = max(raw, (eab - ea - eb).abs().max().item())
            worst["sep"] = max(worst["sep"], (eab - ea - eb - point.detach()).abs().max().item())
            if cname == "default":
                info(f"C{s} energies of the random model [eV]", f"{e.min().item():.1f} .. {e.max().item():.1f}; max |F| {fs:.1f} eV/A; reference on-site energy excluded {model.onsite_ref[framer.z].sum().item():.1f}")
        t = f"[{cname}] "
        report(t + "forces: autograd vs 4-point finite difference, max |dF.u| / |F| (12 frames, 6 below 1.95 A)", worst["fd"], 1e-8)
        report(t + "rotation, energy change [eV]", worst["rot"], 1e-9)
        report(t + "rotation, force change / max |F|", worst["rotF"], 1e-10)
        report(t + "translation, energy change [eV]", worst["tr"], 1e-9)
        report(t + "translation, force change / max |F|", worst["trF"], 1e-10)
        report(t + "permutation of two equivalent H, energy change [eV]", worst["perm"], 1e-9)
        report(t + "permutation, force change / max |F|", worst["permF"], 1e-10)
        report(t + "net force / max |F| (and, with quadrupoles, trace and asymmetry of Q [e A^2])", worst["net"], 1e-10)
        report(t + "total charge of the graph, max |sum q| [e]", worst["charge"], 1e-12)
        report(t + "smallest population N_i/Z_i is above 0.1 (value = 0.1 - min)", 0.1 - popmin, 0.0)
        if model.multipoles > 0:
            report(t + "largest atomic dipole / mu_max - 1 (mu_max = 1 e A)", mumax - 1.0, 0.0)
        if model.multipoles > 1:
            report(t + "largest atomic second moment |Q|_F / q_max - 1 (q_max = 1 e A^2)", qmax - 1.0, 0.0)
        info(t + "moments and charges", f"max |mu| {mumax:.4f} e A, max |Q|_F {qmax:.4f} e A^2; at contact the charge of molecule A reaches {contact:.3e} e")
        report(t + "60 A apart: charge of each molecule, max |sum q| [e]", worst["mol"], 1e-10)
        report(t + "60 A apart: atom charges in the pair frame vs the two monomer frames, max |dq| [e]", worst["atomq"], 1e-10)
        if model.transfer:
            report(t + "60 A apart: electrons donated per atom, pair frame vs monomer frames (no transfer between the molecules), max [e]", worst["gross"], 1e-10)
        if model.transfer and model.transfer_steps > 0:
            info(t + f"transfer residual after {model.transfer_steps} Newton steps, max over the 12 frames [e]", f"{worst['resid']:.2e}")
        if model.induction or model.dispersion:
            report(t + "60 A apart, separate frames: |E_AB - E_A - E_B - E_point(q, mu + p, Q of the monomer frames) - second-order induction - sum C6_ij/R^6| [eV]", worst["sep"], 1e-9)
            info(t + "sizes of the subtracted asymptotes at 60 A [eV]", f"induction {asym_ind:.2e}, dispersion {asym_disp:.2e}" + (f"; over the 12 contact frames after {model.induction_steps} steps: residual {ind_res:.1e} e A, energy bound {ind_bound:.1e} eV" if model.induction else ""))
        else:
            report(t + "60 A apart, separate frames: |E_AB - E_A - E_B - E_point(q, mu, Q of the monomer frames)| [eV]", worst["sep"], 1e-9)
        info(t + "60 A apart: raw |E_AB - E_A - E_B| [eV] (the point-multipole interaction itself)", f"{raw:.3e}")

    # true additivity where no long-range term exists: neutral atoms without multipoles, and electrostatics off
    for name, cfg in (("transfer and multipoles off (neutral spherical atoms, exchange on)", {"transfer": False, "multipoles": 0}), ("electrostatics off (network + anisotropic exchange)", {"electrostatics": False})):
        model = randomised(cfg)
        sep0 = 0.0
        for s in SYSTEMS:
            d = load("dev", s, "cpu", F64)
            x = d["x"][:6].clone()
            n = d["z"].numel()
            nA = 4 if n == 10 else 6
            x[:, nA:, 0] += 60.0
            sep0 = max(sep0, (call(model, Framer(d["z"]), x)[0] - call(model, Framer(d["z"][:nA]), x[:, :nA])[0] - call(model, Framer(d["z"][nA:]), x[:, nA:])[0]).abs().max().item())
        report(f"60 A apart, separate frames, {name}: |E_AB - E_A - E_B| [eV]", sep0, 1e-9)

    # ------------------------------------------------------------------ transfer: certificate, separation scan, removal
    d = load("dev", 1, "cpu", F64)
    framer = Framer(d["z"])
    x = d["x"][:4]
    frames = []
    for s in SYSTEMS:
        ds = load("dev", s, "cpu", F64)
        frames.append((Framer(ds["z"]), ds["x"][torch.cat([ds["strong"].nonzero()[:16, 0], (~ds["strong"]).nonzero()[:16, 0]])]))
    for label, amplitude in (("random parameters, 3 draws", 1.0), ("untrained", 0.0)):
        rows = {}
        for steps in (0, 1, 2, 3, 4, 12):
            res = de = dq = 0.0
            for seed in range(3 if amplitude else 1):
                for fr_, xs_ in frames:
                    e_k, _, o_k = call(randomised({"transfer_steps": steps}, seed=seed, amplitude=amplitude), fr_, xs_)
                    e_c, _, o_c = call(randomised({"transfer_steps": 12}, seed=seed, amplitude=amplitude), fr_, xs_)
                    if steps:
                        res = max(res, o_k["graphs", "transfer_residual"].max().item())
                    de = max(de, (e_k - e_c).abs().max().item())
                    dq = max(dq, (o_k["atoms", "charge"] - o_c["atoms", "charge"]).abs().max().item())
            rows[steps] = (res, de, dq)
        info(f"transfer certificate, {label}, 64 real frames (32 below 1.95 A): Newton steps -> max residual [e] / |E - E(12 steps)| [eV] / |q - q(12 steps)| [e]", "; ".join(f"{k}: {'-' if not k else format(v[0], '.1e')} / {v[1]:.1e} / {v[2]:.1e}" for k, v in rows.items()))
        report(f"transfer, {label}: residual after the default 3 Newton steps [e]", rows[3][0], 1e-5)
        report(f"transfer, {label}: |E(3 steps) - E(12 steps)| [eV]", rows[3][1], 1e-5)
        report(f"transfer, {label}: residual after 12 steps (the iteration converges) [e]", rows[12][0], 1e-13)

    model = randomised({})
    scan = []
    nA = 4
    for shift in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        xs = d["x"][:32].clone()
        xs[:, nA:] += shift * (xs[:, nA:].mean(1, keepdim=True) - xs[:, :nA].mean(1, keepdim=True)) / (xs[:, nA:].mean(1, keepdim=True) - xs[:, :nA].mean(1, keepdim=True)).norm(dim=-1, keepdim=True)
        _, _, o = call(model, framer, xs)
        dmin = (xs[:, :nA, None] - xs[:, None, nA:]).norm(dim=-1).amin((1, 2))
        scan.append(f"+{shift:g} A (closest contact {dmin.min().item():.1f}-{dmin.max().item():.1f} A): {o['atoms', 'charge'].reshape(32, -1)[:, :nA].sum(1).abs().max().item():.1e}")
    info("charge of molecule A [e] against rigid separation along the centre line, random model, 32 frames, max", "; ".join(scan))

    m_off = build("seam2", {"transfer": False}, shift=0.0, scale=1.0, dtype=F64, wrt=())
    with torch.no_grad():
        for p in m_off.density.parameters():
            p.add_(0.3 * torch.randn_like(p))
    out = m_off(framer(x))
    out["graphs", "energy"].sum().backward()
    keys = out.keys(include_nested=True)
    unused = [name for name, p in m_off.named_parameters() if p.grad is None]
    ok = ("atoms", "donated") not in keys and ("graphs", "transfer_residual") not in keys and out["atoms", "charge"].abs().max().item() == 0.0
    ok = ok and all(k in unused for k in ("raw_hop", "raw_gamma", "raw_donor", "raw_acceptor")) and m_off.density.weight.grad[:2].abs().max().item() == 0.0
    report("transfer = False: no transfer columns, every charge exactly 0, hop/gap parameters and the two level outputs outside the graph (0 = yes)", 0.0 if ok else float("inf"), 0.0)
    info("parameters without gradient with transfer = False", ", ".join(unused))

    # ------------------------------------------------------------------ exchange on all pairs: size inside a molecule, sign of S_ij
    captured = []
    original = MultipoleField.overlap_matrix

    def spy(self, pop, mu, theta):
        S = original(self, pop, mu, theta)
        captured.append((S.detach(), self.R.detach()))
        return S

    for label, cfg in (("untrained", {"amplitude": 0.0}), ("random parameters", {}), ("saturated moments", {"moment_gain": 30.0})):
        model = randomised(cfg)
        captured.clear()
        with mock.patch.object(MultipoleField, "overlap_matrix", spy):
            e_on, f_on, _ = call(model, framer, d["x"][:64])
        S, Rb = captured[0]
        kk = torch.nn.functional.softplus(model.raw_K)[framer.z[:, None], framer.z[None, :]]
        kk = 0.5 * (kk + kk.T)
        pair = HARTREE * kk * S
        intra = torch.zeros(10, 10, dtype=torch.bool)
        intra[:4, :4] = intra[4:, 4:] = True
        bonded = (Rb * BOHR < 1.6) & intra
        off = randomised({**cfg, "exchange": False})
        e_off, f_off, _ = call(off, framer, d["x"][:64])
        info(f"exchange on all pairs, {label}, 64 C1 frames", f"E_exch per dimer {(e_on - e_off).min().item():.1f} .. {(e_on - e_off).max().item():.1f} eV, of which pairs inside a molecule {(0.5 * (pair * intra).sum((1, 2))).mean().item():.1f} (mean) and between the molecules {(0.5 * (pair * ~intra).sum((1, 2))).min().item():.2f} .. {(0.5 * (pair * ~intra).sum((1, 2))).max().item():.2f}; largest bonded pair {pair[bonded].max().item():.1f} eV; max |F_exch| {(f_on - f_off).abs().max().item():.1f} eV/A; pairs with S_ij < 0: {(S < 0).sum().item() // 2} of {64 * 45}, most negative pair {pair.min().item():.2f} eV")

    # ------------------------------------------------------------------ induction and dispersion in the model
    # (a) unrolled conjugate gradient on 64 real frames: residual, energy and force error against the step count
    STEPS = (0, 1, 2, 3, 4, 5, 6, 8)
    default_steps = randomised({"induction": True}).induction_steps
    for label, amplitude in (("random parameters, 3 draws", 1.0), ("untrained", 0.0)):
        rows = {k: [0.0, 0.0, 0.0, 0.0] for k in STEPS}
        conv = viol = size = 0.0
        for seed in range(3 if amplitude else 1):
            for fr_, xs_ in frames:
                e_c, f_c, o_c = call(randomised({"induction": True, "induction_steps": 40}, seed=seed, amplitude=amplitude), fr_, xs_)
                conv = max(conv, o_c["graphs", "induction_residual"].max().item())
                size = max(size, o_c["graphs", "induction_energy"].abs().max().item())
                for steps in STEPS:
                    e_k, f_k, o_k = call(randomised({"induction": True, "induction_steps": steps}, seed=seed, amplitude=amplitude), fr_, xs_)
                    gap = (o_k["graphs", "induction_energy"] - o_c["graphs", "induction_energy"]).detach()
                    bound = o_k["graphs", "induction_bound"].detach()
                    row = rows[steps]
                    row[0] = max(row[0], o_k["graphs", "induction_residual"].max().item())
                    row[1] = max(row[1], gap.abs().max().item())
                    row[2] = max(row[2], bound.max().item())
                    row[3] = max(row[3], (f_k - f_c).abs().max().item())
                    viol = max(viol, (gap - bound).max().item(), (-gap).max().item())
        info(f"induction certificate, {label}, 64 real frames (32 below 1.95 A): CG steps -> max residual [e A] / E_ind - E_ind(40 steps) [eV] / certified bound [eV] / |F - F(40 steps)| [eV/A]", "; ".join(f"{k}: {v[0]:.1e} / {v[1]:.1e} / {v[2]:.1e} / {v[3]:.1e}" for k, v in rows.items()))
        info(f"induction, {label}: largest |E_ind| on those frames", f"{size:.2f} eV per dimer")
        report(f"induction, {label}: E_ind after the default {default_steps} steps minus the converged value [eV]", rows[default_steps][1], 1e-6)
        report(f"induction, {label}: forces after the default {default_steps} steps vs converged [eV/A]", rows[default_steps][3], 1e-5)
        report(f"induction, {label}: residual after the default {default_steps} steps [e A]", rows[default_steps][0], 1e-4)
        report(f"induction, {label}: 0 <= E_ind(k steps) - E_ind(40 steps) <= graphs.induction_bound for every k (largest violation [eV])", viol, 1e-12)
        report(f"induction, {label}: residual after 40 steps (the iteration converges) [e A]", conv, 1e-13)

    # (b) polarizability tensor of an isolated molecule: second finite difference of the energy in a uniform field
    #     against the analytic response sum_ij (A^-1)_ij of the functional, and the dipole -dE/dfield against
    #     sum_i (q_i x_i + mu_i + p_i) of the model's columns
    monomers = [("formaldehyde", Framer(d["z"][:4]), d["x"][:4, :4]), ("methanol", Framer(d["z"][4:]), d["x"][:4, 4:])]
    h_au = 1e-2
    volt = h_au * HARTREE / BOHR  # the same step in V/A
    basis3 = torch.eye(3, dtype=F64)
    prior_alpha = {}
    for label, amplitude in (("random parameters", 1.0), ("untrained", 0.0)):
        for steps in (40, default_steps):
            model = randomised({**BOTH, "external_field": True, "induction_steps": steps}, amplitude=amplitude)
            plain = randomised({**BOTH, "induction_steps": steps}, amplitude=amplitude)
            err_a = err_d = err_0 = 0.0
            text = []
            for name, fm, xm in monomers:
                Bm, nm = xm.shape[0], xm.shape[1]
                e0, _, o0, cap = call_response(model, fm, xm, torch.zeros(Bm, 3, dtype=F64))
                err_0 = max(err_0, (e0 - call(plain, fm, xm)[0]).abs().max().item())
                analytic = torch.linalg.inv(response_matrix(cap[0], cap[2])).reshape(Bm, nm, 3, nm, 3).sum((1, 3))  # bohr^3

                def energy_au(v):
                    return call_response(model, fm, xm, (volt * v).expand(Bm, 3))[0] / HARTREE

                finite = torch.zeros(Bm, 3, 3, dtype=F64)
                slope = torch.zeros(Bm, 3, dtype=F64)
                for a_ in range(3):
                    slope[:, a_] = -(energy_au(basis3[a_]) - energy_au(-basis3[a_])) / (2 * h_au)
                    for b_ in range(a_, 3):
                        va, vb = basis3[a_], basis3[b_]
                        finite[:, a_, b_] = finite[:, b_, a_] = -(energy_au(va + vb) - energy_au(va - vb) - energy_au(vb - va) + energy_au(-va - vb)) / (4 * h_au * h_au)
                moment = (o0["atoms", "charge"].reshape(Bm, nm, 1) * xm + o0["atoms", "dipole"].reshape(Bm, nm, 3) + o0["atoms", "induced_dipole"].reshape(Bm, nm, 3)).sum(1).detach() / BOHR
                err_a = max(err_a, ((finite - analytic).abs().amax((1, 2)) / analytic.abs().amax((1, 2))).max().item())
                err_d = max(err_d, (slope - moment).abs().max().item())
                additive = (o0["atoms", "polarizability"].reshape(Bm, nm).sum(1) / BOHR**3).detach()
                text.append(f"{name}: mean {analytic.diagonal(dim1=1, dim2=2).mean(-1)[0].item():.2f} bohr^3, principal values " + ", ".join(f"{v:.2f}" for v in torch.linalg.eigvalsh(analytic[0]).tolist()) + f", sum of the atomic alpha_i {additive[0].item():.2f}")
                if steps == 40 and not amplitude:
                    prior_alpha[name] = analytic[0]
            if steps == 40:
                report(f"polarizability of an isolated molecule, {label}, converged dipoles: finite field (-d2E/dF2, F = 0.01 a.u.) vs sum_ij (A^-1)_ij, 4 frames x 2 molecules, rel", err_a, 1e-8)
                report("same: dipole -dE/dF at F = 0 vs sum_i (q_i x_i + mu_i + p_i) of the columns [e bohr]", err_d, 1e-9)
                report("same: energy with external_field and zero field vs the model without it [eV]", err_0, 1e-12)
                info(f"molecular polarizability of the model, {label} (frame 0)", "; ".join(text))
            else:
                info(f"same with the default {steps} steps (the unrolled energy is not exactly quadratic in the field)", f"finite field vs converged analytic tensor, rel {err_a:.1e}; dipole {err_d:.1e} e bohr")

    # (c) the priors against RHF/6-31G* (finite field, same geometries: the two molecules of dev frame 0 of C1), and the
    #     molecular C6 of the priors against dipole-oscillator-strength values
    symbol = {1: "H", 6: "C", 8: "O"}
    jobs = {name: {"symbols": [symbol[v] for v in fm.z.tolist()], "xyz": xm[0].tolist()} for name, fm, xm in monomers}
    source = "stored values"
    reference = QM_STORED
    if os.path.exists(QM_PYTHON):
        done = subprocess.run([QM_PYTHON, "-c", QM_SCRIPT], input=json.dumps(jobs), capture_output=True, text=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "8", "PYTHONPATH": ""})
        if done.returncode == 0:
            reference, source = json.loads(done.stdout.strip().splitlines()[-1]), "computed now with pyscf"
            report("RHF/6-31G* finite-field polarizabilities recomputed vs the stored tensors, max abs [bohr^3]", max((torch.tensor(reference[k], dtype=F64) - torch.tensor(QM_STORED[k], dtype=F64)).abs().max().item() for k in QM_STORED), 1e-4)
        else:
            info("pyscf run failed, stored values used", done.stderr.strip()[-300:])
    ratio_max = 0.0
    untrained = randomised({**BOTH, "amplitude": 0.0})
    for name, fm, xm in monomers:
        ref = torch.tensor(reference[name], dtype=F64)
        ref = 0.5 * (ref + ref.T)
        mine = prior_alpha[name]
        ratio = mine.diagonal().mean().item() / ref.diagonal().mean().item()
        ratio_max = max(ratio_max, ratio, 1 / ratio)
        _, _, om = call(untrained, fm, xm[:1])
        c6m = pair_c6(om["atoms", "c6"], om["atoms", "polarizability"], om["atoms", "c6"], om["atoms", "polarizability"]).sum().item() / (HARTREE * BOHR**6)
        info(f"species-prior polarizability of {name} vs RHF/6-31G* ({source})", f"mean {mine.diagonal().mean().item():.2f} vs {ref.diagonal().mean().item():.2f} bohr^3 (ratio {ratio:.2f}); principal values " + ", ".join(f"{v:.2f}" for v in torch.linalg.eigvalsh(mine).tolist()) + " vs " + ", ".join(f"{v:.2f}" for v in torch.linalg.eigvalsh(ref).tolist()) + f"; anisotropy (max - min)/mean {((torch.linalg.eigvalsh(mine)[-1] - torch.linalg.eigvalsh(mine)[0]) / mine.diagonal().mean()).item():.2f} vs {((torch.linalg.eigvalsh(ref)[-1] - torch.linalg.eigvalsh(ref)[0]) / ref.diagonal().mean()).item():.2f}")
        info(f"species-prior C6 of the {name} homodimer, sum_ij C6_ij", f"{c6m:.1f} atomic units (dipole oscillator strength value quoted from memory: {C6_LITERATURE[name]})")
    report("species priors: mean molecular polarizability within a factor 2 of RHF/6-31G* for both molecules (value = largest ratio either way)", ratio_max, 2.0)

    # (d) asymptotics on the two monomers of C1 pulled apart along x (centroid distance grows by the shift)
    nA = 4
    fa, fb = Framer(d["z"][:nA]), Framer(d["z"][nA:])
    for label, amplitude in (("untrained", 0.0), ("random parameters", 1.0)):
        m_ind = randomised({"induction": True, "induction_steps": 40}, amplitude=amplitude)
        m_dis = randomised({"dispersion": True}, amplitude=amplitude)
        table_i, table_d = [], []
        dist_err, centre_err, pair_err, mol_err, full_err = {}, {}, {}, {}, {}
        e_ind, e_dis, sep = {}, {}, {}
        for shift in (20.0, 30.0, 40.0, 60.0):
            xs = d["x"][:4].clone()
            xs[:, nA:, 0] += shift
            xs_b = xs / BOHR
            eab, _, oab = call(m_ind, framer, xs)
            ea, _, oa, ca = call_response(m_ind, fa, xs[:, :nA])
            eb, _, ob, cb = call_response(m_ind, fb, xs[:, nA:])
            qq = torch.cat([oa["atoms", "charge"].reshape(4, nA), ob["atoms", "charge"].reshape(4, -1)], 1).detach()
            perm = torch.cat([oa["atoms", "dipole"].reshape(4, nA, 3), ob["atoms", "dipole"].reshape(4, -1, 3)], 1).detach() / BOHR
            total = perm + torch.cat([oa["atoms", "induced_dipole"].reshape(4, nA, 3), ob["atoms", "induced_dipole"].reshape(4, -1, 3)], 1).detach() / BOHR
            ta = torch.cat([oa["atoms", "quadrupole"].reshape(4, nA, 3, 3), ob["atoms", "quadrupole"].reshape(4, -1, 3, 3)], 1).detach() / BOHR**2
            inv_a, inv_b = torch.linalg.inv(response_matrix(ca[0], ca[2])), torch.linalg.inv(response_matrix(cb[0], cb[2]))
            al_a, al_b = inv_a.reshape(4, nA, 3, nA, 3).sum((1, 3)), inv_b.reshape(4, 6, 3, 6, 3).sum((1, 3))
            inter = (oab["graphs", "induction_energy"] - oa["graphs", "induction_energy"] - ob["graphs", "induction_energy"]).detach() / HARTREE
            first, second, centre, static = (torch.zeros(4, dtype=F64) for _ in range(4))
            for k in range(4):
                A_, B_ = slice(0, nA), slice(nA, None)
                e_tot = point_interaction(xs_b[k, A_], qq[k, A_], total[k, A_], ta[k, A_], xs_b[k, B_], qq[k, B_], total[k, B_], ta[k, B_])
                e_perm = point_interaction(xs_b[k, A_], qq[k, A_], perm[k, A_], ta[k, A_], xs_b[k, B_], qq[k, B_], perm[k, B_], ta[k, B_])
                static[k], first[k] = e_tot, e_tot - e_perm  # electrostatics of the static moments; the part carried by p
                ga = point_field(xs_b[k, A_], xs_b[k, B_], qq[k, B_], total[k, B_], ta[k, B_])
                gb = point_field(xs_b[k, B_], xs_b[k, A_], qq[k, A_], total[k, A_], ta[k, A_])
                second[k] = -0.5 * (ga.reshape(-1) @ inv_a[k] @ ga.reshape(-1) + gb.reshape(-1) @ inv_b[k] @ gb.reshape(-1))
                ca_, cb_ = xs_b[k, A_].mean(0, keepdim=True), xs_b[k, B_].mean(0, keepdim=True)
                fa_c = point_field(ca_, xs_b[k, B_], qq[k, B_], total[k, B_], ta[k, B_])[0]
                fb_c = point_field(cb_, xs_b[k, A_], qq[k, A_], total[k, A_], ta[k, A_])[0]
                centre[k] = -0.5 * (fa_c @ al_a[k] @ fa_c + fb_c @ al_b[k] @ fb_c)
            model_second = inter - first
            dist_err[shift] = ((model_second - second).abs() / second.abs()).max().item()
            centre_err[shift] = ((model_second - centre).abs() / centre.abs()).max().item()
            full_err[shift] = (((eab - ea - eb) / HARTREE - static - second).abs() / second.abs()).max().item()
            e_ind[shift] = model_second
            table_i.append(f"+{shift:.0f} A: E_ind {HARTREE * model_second.min().item():.2e} .. {HARTREE * model_second.max().item():.2e} eV, distributed {dist_err[shift]:.1e}, centre {centre_err[shift]:.1e}, total energy {full_err[shift]:.1e}")
            # dispersion
            _, _, oab = call(m_dis, framer, xs)
            _, _, oa = call(m_dis, fa, xs[:, :nA])
            _, _, ob = call(m_dis, fb, xs[:, nA:])
            inter = (oab["graphs", "dispersion_energy"] - oa["graphs", "dispersion_energy"] - ob["graphs", "dispersion_energy"]).detach()
            c6 = torch.stack([pair_c6(oa["atoms", "c6"].reshape(4, nA)[k], oa["atoms", "polarizability"].reshape(4, nA)[k], ob["atoms", "c6"].reshape(4, -1)[k], ob["atoms", "polarizability"].reshape(4, -1)[k]) for k in range(4)]).detach()
            pairs = -(c6 / (xs[:, :nA, None] - xs[:, None, nA:]).norm(dim=-1) ** 6).sum((1, 2))
            rc = (xs[:, :nA].mean(1) - xs[:, nA:].mean(1)).norm(dim=-1)
            mol = -c6.sum((1, 2)) / rc**6
            pair_err[shift] = ((inter - pairs).abs() / pairs.abs()).max().item()
            mol_err[shift] = ((inter - mol).abs() / mol.abs()).max().item()
            e_dis[shift], sep[shift] = inter, rc
            table_d.append(f"+{shift:.0f} A: E_disp {inter.min().item():.2e} .. {inter.max().item():.2e} eV, atom pairs {pair_err[shift]:.1e}, molecular {mol_err[shift]:.1e}")
        slope_i = (torch.log(e_ind[60.0] / e_ind[40.0]) / torch.log(sep[60.0] / sep[40.0]))
        slope_d = (torch.log(e_dis[60.0] / e_dis[40.0]) / torch.log(sep[60.0] / sep[40.0]))
        info(f"induction between the two molecules, {label}, 4 frames: second-order part of the model (E_ind,AB - E_ind,A - E_ind,B minus the electrostatics of the induced dipoles) and its relative deviation from (i) -1/2 G.A^-1.G with the point field G at every atom, (ii) -1/2 F.alpha_mol.F at the centroid, (iii) the same from total energies", "; ".join(table_i))
        # random parameters: induced clouds down to a = 0.4/bohr leave e^{-aR} tails of 1e-3 of this term at 20 A, so 30 A
        near = 30.0 if amplitude else 20.0
        report(f"induction asymptote, {label}: model vs -1/2 G.A^-1.G (distributed response of each molecule, point field of the other's q, mu + p, Q), rel at {near:.0f} / 60 A (remainder: third order, alpha/R^3)", max(dist_err[near], dist_err[60.0]), 1e-3)
        report(f"induction asymptote, {label}: model vs -1/2 F.alpha_mol.F with the molecular polarizability at the centroid, rel at 20 A (leading correction ~ size/R)", centre_err[20.0], 0.3)
        report(f"induction asymptote, {label}: same at 60 A", centre_err[60.0], 0.1)
        report(f"induction asymptote, {label}: total energies, E_AB - E_A - E_B - E_point(q, mu + p, Q) vs -1/2 G.A^-1.G, rel at {near:.0f} A", full_err[near], 1e-3)
        report(f"induction asymptote, {label}: |exponent + 6| of the centroid distance between 40 and 60 A (R^-6; the dipole-quadrupole part of the field adds R^-7)", (slope_i + 6).abs().max().item(), 0.3)
        info(f"dispersion between the two molecules, {label}: E_disp,AB - E_disp,A - E_disp,B and its relative deviation from (i) -sum_ij C6_ij/R_ij^6 over the atom pairs, (ii) -C6_mol/R^6 at the centroid distance", "; ".join(table_d))
        report(f"dispersion asymptote, {label}: model vs -sum_ij C6_ij/R_ij^6 (C6_ij from the monomer columns c6 and polarizability), rel at 20 / 60 A", max(pair_err[20.0], pair_err[60.0]), 1e-6)
        report(f"dispersion asymptote, {label}: model vs -C6_mol/R^6 at the centroid distance, rel at 20 A (leading correction ~ size/R)", mol_err[20.0], 0.3)
        report(f"dispersion asymptote, {label}: same at 60 A", mol_err[60.0], 0.1)
        report(f"dispersion asymptote, {label}: |exponent + 6| of the centroid distance between 40 and 60 A", (slope_d + 6).abs().max().item(), 0.1)

    # (e) positive definiteness and bounds under compression, random parameters: one atom pushed onto another
    worst_eig, worst_low, worst_up, worst_disp = 0.0, -float("inf"), -float("inf"), -float("inf")
    finite, res_max, bound_max, deepest = True, 0.0, 0.0, 0.0
    for seed in range(3):
        model = randomised(BOTH, seed=seed)
        for i, j in ((1, 4), (0, 1), (2, 3)):
            for dist in (0.2, 0.05, 0.01):
                xc = x.clone()
                xc[:, j] = xc[:, i] + torch.tensor([dist, 0.0, 0.0], dtype=F64)
                e, f, o, cap = call_response(model, framer, xc)
                finite = finite and bool(torch.isfinite(e).all() and torch.isfinite(f).all())
                induced, drive, stiff = cap
                intrinsic = stiff - induced.a.detach() ** 3 / 48.0  # 1/alpha0
                Am = response_matrix(induced, stiff)
                # A - diag(1/alpha0) = C >= 0, i.e. A >= diag(1/alpha0); scale: the largest diagonal entry of A
                worst_eig = max(worst_eig, (-torch.linalg.eigvalsh(Am - torch.diag_embed(intrinsic.repeat_interleave(3, dim=1)))[:, 0] / stiff.amax(-1)).max().item())
                e_ind = o["graphs", "induction_energy"].detach() / HARTREE
                floor = -0.5 * (drive.square().sum(-1) / intrinsic).sum(-1)
                worst_low = max(worst_low, ((floor - e_ind) / floor.abs()).max().item())
                c6 = torch.stack([pair_c6(o["atoms", "c6"].reshape(4, -1)[k], o["atoms", "polarizability"].reshape(4, -1)[k], o["atoms", "c6"].reshape(4, -1)[k], o["atoms", "polarizability"].reshape(4, -1)[k]) for k in range(4)]).detach() / (HARTREE * BOHR**6)
                aa = induced.a.detach().expand(4, -1)
                d0 = aa[:, :, None] ** 6 * aa[:, None, :] ** 6 / (72.0 * (aa[:, :, None] + aa[:, None, :]) ** 6) * induced.field.mask
                e_dis = o["graphs", "dispersion_energy"].detach() / HARTREE
                worst_disp = max(worst_disp, ((-0.5 * (c6 * d0).sum((1, 2)) - e_dis) / e_dis.abs()).max().item())
                worst_up = max(worst_up, e_ind.max().item(), e_dis.max().item())
                res_max, bound_max = max(res_max, o["graphs", "induction_residual"].max().item()), max(bound_max, o["graphs", "induction_bound"].max().item())
                deepest = min(deepest, HARTREE * e_ind.min().item())
    report("compression to 0.2, 0.05, 0.01 A, both terms on, 3 pairs x 3 parameter draws x 4 frames: E and F finite (0 = yes)", 0.0 if finite else float("inf"), 0.0)
    report("same: A - diag(1/alpha0) is positive semidefinite, i.e. A >= diag(1/alpha0) > 0 (value = -min eig / max diagonal of A)", worst_eig, 1e-12)
    report("same: E_ind >= -1/2 sum_i alpha0_i |F_i|^2 (value = largest violation / bound)", worst_low, 0.0)
    report("same: E_ind <= 0 and E_disp <= 0 (largest value [Hartree])", worst_up, 0.0)
    report("same: E_disp >= -sum_{i<j} C6_ij D_ij(R = 0) (value = largest violation / |E_disp|)", worst_disp, 0.0)
    info("same: deepest E_ind, and the solver there after the default steps", f"{deepest:.1f} eV; residual {res_max:.1e} e A, energy bound {bound_max:.1e} eV")

    # (f) switches off: the model of before. Same parameters under one seed (the response module is registered last and
    #     draws no random numbers), same state_dict keys, no new columns, energies equal to the stored ones
    worst_gold = worst_prev = 0.0
    previous = None
    if os.path.exists(PREVIOUS):
        spec = importlib.util.spec_from_file_location("seam2_previous", PREVIOUS)
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
    for s in SYSTEMS:
        ds = load("dev", s, "cpu", F64)
        fs_ = Framer(ds["z"])
        model = randomised({})
        e_now, f_now, o_now = call(model, fs_, ds["x"][:4])
        worst_gold = max(worst_gold, (e_now - torch.tensor([float.fromhex(v) for v in GOLDEN[s]], dtype=F64)).abs().max().item())
        if previous is not None:
            old = previous.Seam2(scale=1.0, dtype=F64, wrt=("atoms.pos",))
            old.load_state_dict(model.state_dict())  # strict: the key sets are equal
            old.eval().requires_grad_(False)
            with torch.enable_grad():
                o_old = old(fs_(ds["x"][:4]))
            worst_prev = max(worst_prev, (o_old["graphs", "energy"].detach() - e_now).abs().max().item(), (o_old["atoms", "forces"].detach().reshape(4, -1, 3) - f_now).abs().max().item())
    report("induction = dispersion = False: energies of the random model on 4 + 4 frames vs the values stored from seam2.py before these terms [eV]", worst_gold, 1e-12)
    if previous is not None:
        report("same vs the previous seam2.py itself, loaded from the backup with the same state_dict (strict): max |dE| [eV] and |dF| [eV/A]", worst_prev, 1e-12)
    else:
        info("previous seam2.py not found, direct comparison skipped", PREVIOUS)
    keys = o_now.keys(include_nested=True)
    new_columns = [("atoms", "polarizability"), ("atoms", "induced_dipole"), ("atoms", "c6"), ("graphs", "induction_energy"), ("graphs", "induction_residual"), ("graphs", "induction_bound"), ("graphs", "dispersion_energy")]
    ok = not any(k in keys for k in new_columns) and not any(name.startswith("response") for name, _ in model.named_parameters())
    on = randomised(BOTH)
    shared = [name for name, _ in model.named_parameters()]
    ok = ok and all(torch.equal(dict(on.named_parameters())[name], par) for name, par in model.named_parameters()) and [name for name, _ in on.named_parameters()][: len(shared)] == shared
    report("switches off: no response parameters, none of the new columns; switches on: every other parameter has the same value under the same seed (0 = yes)", 0.0 if ok else float("inf"), 0.0)
    e_on, _, o_on = call(on, framer, x)
    e_off, _, _ = call(randomised({}), framer, x)
    report("both on: E - E(both off) vs graphs.induction_energy + graphs.dispersion_energy (the terms are additive) [eV]", (e_on - e_off - o_on["graphs", "induction_energy"].detach() - o_on["graphs", "dispersion_energy"].detach()).abs().max().item(), 1e-11)
    info("parameters added", f"induction {sum(p.numel() for p in randomised({'induction': True}).response.parameters())}, dispersion {sum(p.numel() for p in randomised({'dispersion': True}).response.parameters())}, both {sum(p.numel() for p in on.response.parameters())} (model without them {sum(p.numel() for p in model.parameters())})")
    info("size of the terms, random parameters, 4 C1 frames [eV per dimer]", f"E_ind {o_on['graphs', 'induction_energy'].min().item():.2f} .. {o_on['graphs', 'induction_energy'].max().item():.2f}, E_disp {o_on['graphs', 'dispersion_energy'].min().item():.3f} .. {o_on['graphs', 'dispersion_energy'].max().item():.3f}")
    base_e, base_f, o_un = call(randomised({**BOTH, "amplitude": 0.0}), framer, d["x"][:64])
    off_e, off_f, _ = call(randomised({"amplitude": 0.0}), framer, d["x"][:64])
    xfar = d["x"][:64].clone()
    xfar[:, 4:, 0] += 60.0
    _, _, o_far = call(randomised({**BOTH, "amplitude": 0.0}), framer, xfar)
    info("untrained model, 64 C1 frames: the two terms", f"E_ind {o_un['graphs', 'induction_energy'].mean().item():+.2f} eV per dimer (mean), of which {o_far['graphs', 'induction_energy'].mean().item():+.2f} inside the two molecules (same frames 60 A apart); E_disp {o_un['graphs', 'dispersion_energy'].mean().item():+.3f}, of which {o_far['graphs', 'dispersion_energy'].mean().item():+.3f} inside the molecules; max |dF| {(base_f - off_f).abs().max().item():.1f} eV/A; largest induced dipole {o_un['atoms', 'induced_dipole'].norm(dim=-1).max().item():.3f} e A")

    # ------------------------------------------------------------------ switches
    vals = {}
    for name, cfg in {
        "all off": {"electrostatics": False, "exchange": False},
        "no elst": {"electrostatics": False},
        "no multipoles": {"multipoles": 0},
        "no exchange": {"exchange": False},
        "no transfer": {"transfer": False},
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

    # size of each part in the model as constructed (what the atom energies have to absorb before any training)
    base_e, base_f, _ = call(randomised({"amplitude": 0.0}), framer, d["x"][:64])
    parts = []
    for name, cfg in (("exchange", {"exchange": False}), ("transfer", {"transfer": False}), ("electrostatics with transfer", {"electrostatics": False})):
        e, f, _ = call(randomised({**cfg, "amplitude": 0.0}), framer, d["x"][:64])
        parts.append(f"{name} {(base_e - e).mean().item():+.1f} eV (max |dF| {(base_f - f).abs().max().item():.0f} eV/A)")
    info("untrained model, 64 C1 frames: mean contribution of a part to the energy", "; ".join(parts) + f"; total {base_e.mean().item():+.1f} eV, max |F| {base_f.abs().max().item():.0f} eV/A")

    # ------------------------------------------------------------------ coincident exponents and a 0.2 A contact in the model
    model = randomised({})
    with torch.no_grad():
        model.ref_width[:, 1] = model.ref_width[:, 0]  # both clouds and the multipolar cloud of every species: one exponent
        model.width_shift[:, 1] = model.width_shift[:, 0]
        model.multipole_shift.zero_()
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

    # ------------------------------------------------------------------ compression scan of the model (boundedness)
    SCAN = (2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01)
    for cname, cfg in (("default", {}), ("no-transfer", {"transfer": False}), ("saturated-moments", CONFIGS["saturated-moments"]), ("untrained", CONFIGS["untrained"]), ("both-on", BOTH)):
        finite, rise, lines, pop_low, res_max = True, float("inf"), [], float("inf"), 0.0
        for seed in range(3):
            model = randomised(cfg, seed=seed)
            e0 = call(model, framer, x)[0]
            for i, j in ((1, 4), (0, 1), (2, 3)):
                es = []
                for dist in SCAN:
                    xc = x.clone()
                    xc[:, j] = xc[:, i] + torch.tensor([dist, 0.0, 0.0], dtype=F64)
                    e, f, o = call(model, framer, xc)
                    finite = finite and bool(torch.isfinite(e).all() and torch.isfinite(f).all())
                    pop_low = min(pop_low, ((model.valence[framer.z] - o["atoms", "charge"].reshape(4, -1)) / model.valence[framer.z]).min().item())
                    if model.transfer:
                        res_max = max(res_max, o["graphs", "transfer_residual"].max().item())
                    es.append(e - e0)
                rise = min(rise, es[SCAN.index(0.2)].min().item())
                if seed == 0:
                    lines.append(f"atoms {i},{j}: " + ", ".join(f"{dist} A {v.min().item():+.0f}" for dist, v in zip(SCAN, es)))
        report(f"[{cname}] one atom pushed onto another, 2 A to 0.01 A, 3 pairs x 3 parameter draws x 4 frames: E and F finite (0 = yes)", 0.0 if finite else float("inf"), 0.0)
        report(f"[{cname}] same: smallest N_i/Z_i stays above 0.1 (value = 0.1 - min)", 0.1 - pop_low, 0.0)
        info(f"[{cname}] same: lowest E(0.2 A) - E(frame) [eV]" + (f"; largest transfer residual after {model.transfer_steps} Newton steps {res_max:.1e} e" if model.transfer else ""), f"{rise:+.1f}")
        for line in lines:
            info(f"[{cname}] E(d) - E(frame), lowest of 4 frames [eV]", line)

    # ------------------------------------------------------------------ float32 against float64
    xs32 = d["x"][:64].float()
    for label, amplitude, tol_e, tol_f in (("untrained model", 0.0, 2e-4, 2e-4), ("random parameters", 1.0, 1e-3, 1e-3)):
        for cname in ("default", "no-transfer", "both-on", "induction", "dispersion-only"):
            m64 = randomised(CONFIGS[cname], amplitude=amplitude)
            m32 = randomised(CONFIGS[cname], dtype=torch.float32, amplitude=amplitude)
            m32.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
            m64.load_state_dict({k: v.double() for k, v in m32.state_dict().items()})
            e64, f64, o64 = call(m64, framer, xs32.double())
            e32, f32, o32 = call(m32, Framer(d["z"]), xs32)
            de, df = (e32.double() - e64).abs(), (f32.double() - f64).abs()
            report(f"float32 vs float64, {label}, [{cname}], 64 real frames: max |dE| [eV]", de.max().item(), tol_e)
            report(f"float32 vs float64, {label}, [{cname}]: max |dF| [eV/A]", df.max().item(), tol_f)
            info("  rms", f"dE {de.square().mean().sqrt().item():.2e} eV of |E| <= {e64.abs().max().item():.1f}; dF {df.square().mean().sqrt().item():.2e} eV/A of |F| <= {f64.abs().max().item():.1f}; max |dq| {(o32['atoms', 'charge'].double() - o64['atoms', 'charge']).abs().max().item():.1e} e")
    m32 = randomised({}, dtype=torch.float32)
    xc32 = xs32[:4].clone()
    finite = True
    for dist in (0.2, 0.05, 0.01):
        xc32[:, 4] = xc32[:, 1] + torch.tensor([dist, 0.0, 0.0])
        e, f, _ = call(m32, Framer(d["z"]), xc32)
        finite = finite and bool(torch.isfinite(e).all() and torch.isfinite(f).all())
    xc32 = xs32[:4].clone()
    xc32[:, 4:, 0] += 60.0
    e, f, _ = call(m32, Framer(d["z"]), xc32)
    report("float32: finite E and F at 0.2, 0.05 and 0.01 A contacts and at 60 A separation (0 = yes)", 0.0 if finite and bool(torch.isfinite(e).all() and torch.isfinite(f).all()) else float("inf"), 0.0)

    # ------------------------------------------------------------------ compile trace
    for cname, cfg in CONFIGS.items():
        model = randomised(cfg)
        fr = Framer(d["z"], typed=cfg.get("roles", False))
        model(fr(x))  # one eager forward first
        summary = Compiler.explain(model, model.derivative.mark_leaves(fr(x)))
        report(f"[{cname}] dynamo explain of energy + forces: graph breaks (graphs = {summary.graph_count})", float(summary.graph_break_count if summary.graph_count == 1 else float("inf")), 0.0)
        for reason, site in zip(summary.break_reasons, summary.break_sites):
            info("break", f"{site}: {reason[:300]}")

else:
    # ------------------------------------------------------------------ timing against seam.py (untrained models, CPU)
    # ``timing``: eager, every configuration. ``timing compiled <name>``: one model through torch.compile
    # (inductor on CPU needs minutes per model, so one model per run).
    d = load("dev", 1, "cpu", torch.float32)
    x = d["x"][:64].float()
    framer = Framer(d["z"])
    MODELS = {
        "seam": ("seam", {}),
        "seam-exch_all": ("seam", {"exch_all": True}),
        "seam2": ("seam2", {}),
        "seam2-steps0": ("seam2", {"transfer_steps": 0}),
        "seam2-notransfer": ("seam2", {"transfer": False}),
        "seam2-dipoles": ("seam2", {"multipoles": 1}),
        "seam2-bare": ("seam2", {"multipoles": 0, "transfer": False}),
        "seam2-induction": ("seam2", {"induction": True}),
        "seam2-induction-steps0": ("seam2", {"induction": True, "induction_steps": 0}),
        "seam2-dispersion": ("seam2", {"dispersion": True}),
        "seam2-both": ("seam2", {"induction": True, "dispersion": True}),
    }
    info("timing setup", f"untrained models, float32, 64 C1 frames (10 atoms) per call, energy + forces, torch {torch.__version__}")

    def clock(fn, reps=20):
        for _ in range(3):
            fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return 1e3 * (time.perf_counter() - t0) / reps

    def both(fn):
        out = []
        for threads in (1, 16):
            torch.set_num_threads(threads)
            out.append(clock(fn))
        return out

    if len(sys.argv) > 3 and sys.argv[2] == "compiled":
        kind, cfg = MODELS[sys.argv[3]]
        model = randomised(cfg, dtype=torch.float32, amplitude=0.0, kind=kind)
        eager = both(lambda: model(framer(x)))
        t0 = time.perf_counter()
        compiled = Compiler(fullgraph=True, dynamic=False)(model)
        run = lambda: compiled(model.derivative.mark_leaves(framer(x)))  # noqa: E731
        run()
        wait = time.perf_counter() - t0
        fast = both(run)
        info(f"{sys.argv[3]}: ms per call at 1 / 16 threads", f"eager {eager[0]:.1f} / {eager[1]:.1f}, compiled {fast[0]:.1f} / {fast[1]:.1f} (compile {wait:.0f} s)")
    else:
        rows = {}
        for name, (kind, cfg) in MODELS.items():
            model = randomised(cfg, dtype=torch.float32, amplitude=0.0, kind=kind)
            rows[name] = both(lambda: model(framer(x)))
            info(f"{name}: eager ms per call at 1 / 16 threads", f"{rows[name][0]:.1f} / {rows[name][1]:.1f}; ratio to seam {rows[name][0] / rows['seam'][0]:.2f} / {rows[name][1] / rows['seam'][1]:.2f}")
        info("cost of the transfer inside seam2 (eager, 1 thread)", f"3 Newton steps {rows['seam2'][0] - rows['seam2-notransfer'][0]:.1f} ms, closed form {rows['seam2-steps0'][0] - rows['seam2-notransfer'][0]:.1f} ms")
        for name in ("seam2-induction", "seam2-induction-steps0", "seam2-dispersion", "seam2-both"):
            info(f"{name} against the default seam2 (eager)", f"+{rows[name][0] - rows['seam2'][0]:.1f} ms at 1 thread (x{rows[name][0] / rows['seam2'][0]:.2f}), +{rows[name][1] - rows['seam2'][1]:.1f} ms at 16 threads (x{rows[name][1] / rows['seam2'][1]:.2f})")
        torch.set_num_threads(16)
        counts = {}
        for name in ("seam2", "seam2-induction", "seam2-induction-steps0", "seam2-dispersion", "seam2-both"):
            model = randomised(MODELS[name][1], dtype=torch.float32, amplitude=0.0)
            with torch._dynamo.config.patch(trace_autograd_ops=True):
                traced = torch._dynamo.explain(model)(model.derivative.mark_leaves(framer(x)))
            counts[name] = (sum(len(g.graph.nodes) for g in traced.graphs), traced.op_count, traced.graph_count)
        info("FX graph of energy + forces as dynamo traces it (the backward pass is one autograd.grad node there): nodes / call ops / graphs", "; ".join(f"{k} {v[0]} / {v[1]} / {v[2]}" for k, v in counts.items()))

print(f"\n{'ALL PASS' if not FAILED else f'{len(FAILED)} FAILED'}")
for name in FAILED:
    print("  failed:", name)
