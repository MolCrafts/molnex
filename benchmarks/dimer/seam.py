"""Seam: invariant atom network + explicit Slater-density electrostatics and overlap repulsion.

**Untrained prototype.** Nothing in this file has been fitted or scored; the
numbers below are starting values. Identities are checked by
``theory/seam_checks.py`` (CPU, float64, random parameters).

Energy (interface: positions in Å, energies in eV; everything between the
network and the final sum is in atomic units, bohr and Hartree, converted with
:mod:`molix.units`)::

    E = sum_i e_i  +  E_elst - sum_i E_ref(z_i)  +  E_exch  (+ E_ind)

``E_ref(z)`` is the on-site Coulomb energy of the reference atom of the species (prior populations and
exponents; buffer ``onsite_ref`` [eV], about -2.4 keV per dimer). It is a constant per composition, so
forces are untouched, and it is never added and subtracted: the on-site part is coded as the difference
(section 3, "float32").

**1. Network** (no message-passing library, no fragment labels). With
``u_ij = (x_j - x_i)/r_ij``, Gaussian radial functions ``phi_k`` times a C2
cutoff, and neighbour scalars ``s_jc`` (round 1: an element embedding; round 2:
a linear map of the round-1 features of atom ``j``)::

    M0_ic = sum_j s_jc R0_c(r_ij)                 R_lc(r) = sum_k W_lck phi_k(r)
    M1_ic = sum_j s_jc R1_c(r_ij) u_ij
    M2_ic = sum_j s_jc R2_c(r_ij) (u_ij u_ij - 1/3)
    inv_i = asinh(scale * [M0, M1_c.M1_c', M2_c:M2_c', M1_c.M2_c'.M1_c])
    h1 = MLP([embed(z_i), inv^(1)]),   h2 = MLP([h1, inv^(2)])

Heads on ``h2``: the atom energy ``e_i``, and (zero-initialised, so the untrained
model sits on the element priors) the density parameters of the atom.

Optional extensions, all off by default (the network above is then unchanged, parameter for parameter):
``tensor_messages`` (rounds after the first also receive the neighbours' vector and tensor moments, and
invariants that contract the atom's moments of two successive rounds), ``rounds`` (more than two rounds) and
``cubic`` (``tr(M2^3)``, ``|M2.M1|^2`` per channel). Equations and the parity argument: :meth:`Seam._round`.

**2. Density of an atom**: a point core ``Z_i`` (valence count: H 1, C 4, O 6),
``K`` spherical Slater clouds ``rho_ik(r) = N_ik b_ik^3/(8 pi) exp(-b_ik r)``
and a dipole carried by a Slater cloud, charge density ``-mu_i . grad g_i``,
``g_i(r) = c_i^3/(8 pi) exp(-c_i r)``. The moment is bounded::

    m_i = sum_c d_ic M1_ic,     mu_i = mu_max tanh(|m_i|/mu_max) m_i/|m_i|,   mu_max = 1 e Å

(round-2 vector moments with invariant coefficients: equivariant without a
local frame; ``tanh(s)/s`` is evaluated as a function of ``s^2``, by its series
below ``s^2 = 1e-4``, so the gradient at ``m = 0`` is finite). 1 e Å is 2.6 times
the dipole of a whole water molecule; distributed-multipole atomic dipoles of
H, C, O in organic molecules are a few tenths of e Å. Exponents
``b_ik = b0_k(z_i) exp(w_k(z_i) + ln 2 tanh(.))`` stay within a factor 2 of the
species value; populations are ``N_ik = N_i f_ik``, ``f = softmax`` over the clouds.
The dipole cloud has its own exponent per species, ``c(z) = b0_0(z) 2^tanh(p_z)``
(one learnable ``p_z``, start 0: the width of the first valence cloud). It is not
tied to ``b_i0`` because the density an s-p hybrid adds to a shell of exponent
``b`` is ``~ r cos(theta) e^{-br}``, not ``grad e^{-br} ~ cos(theta) e^{-br}``: the
best single-exponent stand-in has a different exponent, and ``b_i0`` is already
fixed by the penetration of the charge.
The atom populations are an exact projection, not a linear solve::

    N_i = Z_frag * Z_i exp(u_i) / sum_{j in frag(i)} Z_j exp(u_j),   u_i = 4 tanh(-(chi_i + s_i g_i)/4)

so every fragment is neutral to round-off and ``N_i > 0`` always (the bordered
linear solve of ``overlap.py`` conserves charge but cannot keep populations
non-negative, and Slater populations must be). ``chi_i`` is the latent
electronegativity, ``s_i > 0`` the softness (inverse hardness, 1/Hartree).
Round 0 has ``g = 0``. Each response round sets ``g_i = sum_k f_ik dE_mono/dN_ik``
from the previous populations, where ``E_mono`` is the charge part of
``E_elst`` with the two-centre terms multiplied by the network cutoff. The cutoff makes
the response strictly local, so molecules beyond ``r_cut`` do not move each
other's charges; the rounds are an unrolled map inside the differentiated
graph, not a converged minimisation, and the energy is an explicit function of
the final populations at any round count. Charges are ``q_i = Z_i - N_i``.

**3. Electrostatics**: the Coulomb energy of these distributions over all
ordered atom pairs, no cutoff, no exclusion list, no damping function. Every
term is an integral of the densities above; the dipole terms are derivatives of
the same two scalar kernels ``V`` (core-cloud) and ``T`` (cloud-cloud), because
``-mu . grad_r g(r - x_i) = mu . grad_{x_i} g``::

    E_elst = 1/2 sum_{i!=j} Z_i Z_j / R
           -     sum_{i!=j} Z_i N_jl V(R; b_jl)
           + 1/2 sum_{i!=j} N_ik N_jl T(R; b_ik, b_jl)
           +     sum_i [ -Z_i N_ik b_ik/2 + 1/2 N_ik N_il T(0; b_ik, b_il) ]
           -     sum_{i!=j} (mu_i . u_ij) [ Z_j V'(R; c_i) - sum_l N_jl T'(R; c_i, b_jl) ]
           - 1/2 sum_{i!=j} [ (T'/R) mu_i.mu_j + (T'' - T'/R) (mu_i.u_ij)(mu_j.u_ij) ](R; c_i, c_j)
           +     sum_i c_i^3 |mu_i|^2 / 96

    V(R; b)    = [1 - e^{-bR} (1 + bR/2)] / R                      potential of a unit cloud, V(0) = b/2
    V'/R       = -[1 - e^{-t} (1 + t + t^2/2)] / R^3,  V'' = [2 - e^{-t} (2 + 2t + t^2 + t^3/2)] / R^3,  t = bR
    T(R; a, a) = [1 - e^{-x} (1 + 11x/16 + 3x^2/16 + x^3/48)] / R,  x = aR
    T(R; a, b) = [1 - A e^{-aR} - B e^{-bR}] / R,
                 A = b^4 (1 + 2a^2/(a^2-b^2) + aR/2) / (a^2-b^2)^2,   B = A with a <-> b
    T(0; a, b) = ab (a^2 + 3ab + b^2) / (2 (a+b)^3)                 (= 5a/16 at a = b)

The on-site line is the ``i = j`` term of the same double sum: the cloud
self-energy is ``1/2 N^2 T(0; b, b) = 5 b N^2 / 32`` (the two-electron integral
``(1s1s|1s1s) = 5 zeta/8`` at orbital exponent ``zeta = b/2``, times the 1/2 of
a self-energy), which makes the form positive in the populations. The core's
own divergent self-energy is a constant of the model and omitted.

Dipoles. Beyond the clouds ``V' -> -1/R^2``, ``T' -> -1/R^2``, ``T'' -> 2/R^3`` up
to terms ``e^{-bR}``, so lines 5 and 6 become the point-dipole expressions
``-Phi_j'(R) (mu_i.u_ij)`` and ``[mu_i.mu_j - 3 (mu_i.u)(mu_j.u)]/R^3``: the far field
is that of the point charges ``q_i`` and point dipoles ``mu_i`` whatever the
exponents are. At contact nothing diverges: ``T`` is even in ``R`` to fifth order,
so ``T'/R`` and ``T''`` both tend to ``T''(0) = -(4 pi/3) O(0) = -a^3 b^3/(6 (a+b)^3)``
(``O(0) = a^3 b^3/(8 pi (a+b)^3)`` is the overlap of the two clouds), the dipole-dipole
energy tends to ``a^3 b^3/(6 (a+b)^3) mu_i.mu_j``, and ``V'/R, V'' -> -b^3/6``. The last line
is the ``i = j`` term of the dipole-dipole sum, ``1/2 (c^3/48) mu^2``: the Coulomb
self-energy of the dipolar density, ``(mu^2/3 pi) int k^2 ghat(k)^2 dk`` with
``ghat = c^4/(c^2+k^2)^2``. It is positive and quadratic, so the energy itself
resists a growing dipole (0.26 Hartree per (e bohr)^2 at ``c = 2.94``). The radial
derivatives are closed forms (:func:`slater_pair_derivatives`,
:func:`slater_potential_derivatives`), not autograd.

float32. The model evaluates ``E_elst - sum_i E_ref`` in a form whose terms are
small when the atoms are near their reference: with ``q = Z - N``,
``v = 1/R - V = e^{-bR}(1 + bR/2)/R`` and ``tau = 1/R - T`` formed directly, lines 1-3 are
``1/2 sum q_i q_j/R + sum Z_i N_jl v - 1/2 sum N_ik N_jl tau``; ``q`` comes from
``N_i - Z_i = Z_i (expm1(u_i) - m)/(1 + m)``, cloud fractions and exponents are
prior + difference (``expm1`` / ``log1p``), and line 4 minus ``E_ref`` is
:meth:`SlaterField.onsite_difference`.

``T`` is evaluated in the variables ``s = (a+b)/2``, ``x = sR``, ``q = ((a-b)/(a+b))^2``, ``w = q x^2 = ((a-b)R/2)^2``::

    1/R - T = e^{-x} [P0(x,q) + Pc(x,q) C2(w) + Ps(x,q) S2(w)] / R
    C2 = (cosh y - 1 - y^2/2)/y^4,   S2 = (sinh y - y - y^3/6)/y^5,   w = y^2

with polynomials ``P0, Pc, Ps`` generated by exact rational arithmetic from the closed form
(:class:`SlaterKernels`). ``C2`` and ``S2`` are entire functions of ``w``, evaluated by their Taylor series
for ``w < 2.25`` and in closed form otherwise, so there is no division by ``a - b`` anywhere and ``a = b`` is an
ordinary point. ``O``, ``T'/R`` and ``T''`` have the same form with other polynomials. The polynomials are
divided by the power of ``x`` of their prefactor analytically (in ``x`` and ``q`` every term is divisible), and
the part ``[1 - e^{-x} (1 + x + x^2/2)]/x^3`` of ``T'/R`` and ``T''``, which is where a closed form loses its
digits at small ``R``, is one function ``E_3(x)`` of one variable (:meth:`SlaterKernels.tail`: series below
``x = 1``, closed form above). Kernels and derivatives are therefore the same expression at every ``R >= 0``,
finite and accurate down to ``R = 0``, with no small-``R`` series of the kernels themselves.

Symmetry. ``tau``, ``O`` and the kernels of two dipole clouds are symmetric under the exchange of the two
atoms; they are evaluated on the ``n (n-1)/2`` pairs ``i < j`` and gathered into ``(n, n)``.

**4. Exchange (Pauli) repulsion** from the valence density overlap::

    S_ij = sum_kl N_ik N_jl O(R; b_ik, b_jl),   O = -(1/4 pi) laplacian T
    O(R; a, a) = a^3 (3 + 3x + x^2) e^{-x} / (192 pi)
    E_exch = sum_{i<j} K(z_i, z_j) [(S_ij + eps)^alpha - eps^alpha]

``K > 0`` per species pair (start 5.13 Hartree), one ``alpha`` (start 0.93),
``eps = 1e-8``; pairs in different fragments by default, every pair ``i != j``
with ``exch_all``. ``O`` uses the same ``(x, y)`` evaluation as ``T``.
The 5.13 Eh / 0.93 pair was fitted in ``theory/swarm/dimerdecomp`` to the
overlap of whole molecular densities, not to a sum over atom pairs, so it is a
starting value only.

**5. Induction** (off by default, not validated): direct, non-iterated
``E_ind = -1/2 sum_i alpha_i |F_i|^2``. The induced dipole of atom ``i`` is a
Slater dipole cloud of exponent ``c_i`` like the permanent one, so ``F_i`` is the
field of the atoms of the other fragments averaged over that cloud, the same
kernels as lines 5 and 6 of ``E_elst`` (``-mu_i . F_i`` is that energy)::

    F_i = sum_j { [Z_j V'(R; c_i)/R - sum_l N_jl T'(R; c_i, b_jl)/R] y_ij
                  + (T'/R) mu_j + (T'' - T'/R) (mu_j.u_ij) u_ij },     y_ij = x_j - x_i

Every kernel is bounded, so the term is finite at any distance (the field of a
core is at most ``0.085 Z c^2``). ``alpha`` starts at H 3, C 9, O 6 bohr^3,
order-of-magnitude values. It has no self-consistency and no induced-dipole
self-energy beyond ``-1/2 alpha F^2``.

Compile: ``energy`` plus forces traces as one dynamo graph with zero breaks
when the positions enter as a live leaf (``Derivative.mark_leaves``).

Switches (a switched-off part is not computed): ``electrostatics``,
``dipoles``, ``exchange``, ``response`` (number of rounds), ``induction``.

Priors. Slater exponents (bohr^-1) are the monomer-potential fits of
``theory/swarm/dimerdecomp/shapes.json`` (``slater_L2``): with ``roles`` the
seven role values, otherwise their element means H 2.941, C 1.921, O 2.620.
With two clouds the second starts at 0.6 of the prior width with 10 % of the
population. The priors are buffers (``ref_width``, ``ref_split``); the learnable
species parameters ``width_shift``, ``split_shift``, ``dipole_shift`` are shifts
from them and start at zero.

Sources of the two-centre formulas: C. A. Coulson, Proc. Camb. Phil. Soc. 38,
210 (1942); C. C. J. Roothaan, J. Chem. Phys. 19, 1445 (1951) (1s Slater
Coulomb and overlap integrals); the density-exponent form of ``T`` used here is
the one of J. A. Rackers et al., Phys. Chem. Chem. Phys. 19, 276 (2017); the
overlap model of exchange follows M. J. Van Vleet et al., J. Chem. Theory
Comput. 12, 3851 (2016) and J. A. Rackers and J. W. Ponder, J. Chem. Phys. 150,
084104 (2019). The citations are from memory; every formula is checked against
numerical quadrature in ``theory/seam_checks.py``.
"""

from __future__ import annotations

import math
from fractions import Fraction

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential
from molix.units import units

BOHR = (1.0 * units.bohr).to("angstrom").value  # Å per bohr
HARTREE = (1.0 * units.hartree).to("eV").value  # eV per Hartree
NUM_SPECIES = 10  # species codes 0..9 (elements, or the role codes of data.ROLES)
#: valence electrons per species code; codes 1-3 are H, 5-6 C, 8-9 O in both codings
VALENCE = (0.0, 1.0, 1.0, 1.0, 0.0, 4.0, 4.0, 0.0, 6.0, 6.0)
#: Slater exponents [1/bohr], dimerdecomp/shapes.json slater_L2: element means, and the role fits
WIDTH_ELEMENT = (2.0, 2.941, 2.941, 2.941, 2.0, 1.921, 1.921, 2.0, 2.620, 2.620)
WIDTH_ROLE = (2.0, 3.0067, 3.21, 2.6063, 2.0, 2.0146, 1.8277, 2.0, 2.5846, 2.6544)
POLARIZABILITY = (1.0, 3.0, 3.0, 3.0, 1.0, 9.0, 9.0, 1.0, 6.0, 6.0)  # bohr^3, starting values
EPS_OVERLAP = 1e-8
LN2 = math.log(2.0)
#: Fixed scales of the moments a later round receives from the round before (vector, tensor); see ``Seam._round``.
#: Each rank receives several passing terms with the radial statistics of the direct term; 0.7 keeps the moment
#: size level from round to round (measured at the start on 64 training frames per system, C = 8, hidden 128:
#: rms |M1| 0.71, 0.67, 0.70 and rms |M2| 0.69, 0.53, 0.74 in rounds 1, 2, 3).
PASS = 0.7
#: Starting scale of the quartic invariant ``|M2.M1|^2`` (start rms 0.2 to 0.9 with it; the other groups 0.1 to 1.2).
QUARTIC = 0.5


#: ``n: (switch, terms in float64, terms in float32)`` of :meth:`SlaterKernels.tail`: series below the switch (truncation
#: below 1e-17 / 1e-9 of the value), closed form above it (it loses at most a factor 20 there)
TAIL_SERIES = {1: (0.5, 16, 9), 3: (1.0, 18, 11), 5: (2.0, 21, 13), 8: (4.0, 26, 16)}
#: ``k: (switch in w, terms in float64, terms in float32)`` of ``C_k``, ``S_k``, same criteria (loss at most a factor 55)
HYPERBOLIC_SERIES = {2: (2.25, 10, 7), 3: (4.0, 11, 7), 4: (9.0, 12, 8)}


def _horner(coefficients, t: torch.Tensor) -> torch.Tensor:
    """``sum_k coefficients[k] t^k`` (at least two coefficients, the last one not zero); zero coefficients cost no addition."""
    acc = coefficients[-1]
    for c in reversed(coefficients[:-1]):
        acc = acc * t if c == 0.0 else acc * t + c
    return acc


class _Poly:
    """Polynomial in ``x`` and ``w`` with exact rational coefficients ``{(i, j): c}``; import-time algebra only."""

    def __init__(self, terms: dict | None = None) -> None:
        self.terms = {k: Fraction(v) for k, v in (terms or {}).items() if v != 0}

    def __add__(self, other):
        other = other if isinstance(other, _Poly) else _Poly({(0, 0): other})
        out = dict(self.terms)
        for k, v in other.terms.items():
            out[k] = out.get(k, 0) + v
        return _Poly(out)

    __radd__ = __add__

    def __neg__(self):
        return _Poly({k: -v for k, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-other if isinstance(other, _Poly) else -Fraction(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, _Poly):
            return _Poly({k: v * Fraction(other) for k, v in self.terms.items()})
        out: dict = {}
        for (i, j), v in self.terms.items():
            for (k, l), u in other.terms.items():
                out[(i + k, j + l)] = out.get((i + k, j + l), 0) + v * u
        return _Poly(out)

    __rmul__ = __mul__

    def euler(self):
        """``(x d/dx + y d/dy) P`` with ``w = y^2``."""
        return _Poly({(i, j): (i + 2 * j) * v for (i, j), v in self.terms.items()})


def _start_polynomials() -> tuple[tuple[_Poly, _Poly, _Poly], tuple[_Poly, _Poly, _Poly]]:
    """``P0, Pc, Ps`` of ``1 - R T = e^{-x} G/(32 x^3)`` and of ``O = e^{-x} G/(128 pi x^3 R^3)``, ``G = P0 + Pc C2 + Ps S2``."""
    x, w = _Poly({(1, 0): 1}), _Poly({(0, 1): 1})
    f = Fraction
    x2 = x * x
    x3 = x2 * x
    x4 = x2 * x2
    x6 = x3 * x3
    x8 = x4 * x4
    third = (1 + x) * f(1, 3)
    p0 = x3 * (32 + x * (22 + x * (6 + x * f(2, 3)))) + w * (x2 * (12 + x * (12 + x * (5 + x))) + w * (-2 - x * (2 + x2 * f(2, 3)) - w * third))
    pc = 2 * x6 + w * (x3 * (4 * x + 32) - w * 6 * x2)
    ps = -2 * x6 + w * (x4 * (6 * x + 18) + w * (x2 * (18 - 4 * x) - w * (2 * x + 2)))
    q0 = x6 * (2 + x * (2 + x * f(2, 3))) + w * (
        x4 * (-6 + x * (-6 + x * (f(-5, 3) + x * f(1, 3)))) + w * (x2 * (6 + x * (6 + x * (1 - x))) + w * (-2 + x * (-2 + x * (f(1, 3) + x)) - w * third))
    )
    qc = 2 * x8 + w * (-6 * x6 + w * (6 * x4 - w * 2 * x2))
    qs = -2 * x8 + w * (x6 * (2 * x + 8) + w * (-1 * x4 * (6 * x + 12) + w * (x2 * (6 * x + 8) - w * (2 * x + 2))))
    return (p0, w * pc, w * ps), (q0, w * qc, w * qs)


def _ladder_polynomials(start: tuple[_Poly, _Poly, _Poly], shifts: tuple[int, ...]) -> list[tuple[_Poly, _Poly, _Poly]]:
    """``(P0, Pc, Ps)`` of ``G`` and of ``(D - x - k) ... G`` for the successive ``k`` in ``shifts``."""
    x, w = _Poly({(1, 0): 1}), _Poly({(0, 1): 1})
    out = [start]
    p0, pc, ps = start
    for k in shifts:
        p0, pc, ps = (
            p0.euler() - (x + k) * p0 + pc * Fraction(1, 6),
            pc.euler() - (x + (k + 4)) * pc + ps,
            ps.euler() - (x + (k + 5)) * ps + w * pc,
        )
        out.append((p0, pc, ps))
    return out


def _reduced(polys: tuple[_Poly, _Poly, _Poly], k: int, scale, divide: int, tail: int = 0) -> list[dict]:
    """``[P0 + Pc C2 + Ps S2] / scale - x^3 sum_{m<tail} x^m/m!``, divided by ``x^divide``, in ``x`` and ``q = w/x^2``.

    Returned as the coefficients ``{(i, j): c}`` of ``x^i q^j`` of the three polynomials that multiply
    ``1``, ``C_k`` and ``S_k`` (``C_2 = sum_{j<k-2} w^j/(2j+4)! + w^{k-2} C_k``, likewise ``S``). Raises if the
    division is not exact term by term.
    """
    p0, pc, ps = polys
    w = _Poly({(0, 1): 1})
    wp = _Poly({(0, 0): 1})
    for j in range(k - 2):
        p0 = p0 + pc * wp * Fraction(1, math.factorial(2 * j + 4)) + ps * wp * Fraction(1, math.factorial(2 * j + 5))
        wp = wp * w
    out = []
    for n, p in enumerate((p0, pc * wp, ps * wp)):
        terms: dict = {}
        for (i, j), v in p.terms.items():
            terms[(i + 2 * j, j)] = terms.get((i + 2 * j, j), 0) + v / Fraction(scale)
        if n == 0:
            for m in range(tail):
                terms[(m + 3, 0)] = terms.get((m + 3, 0), 0) - Fraction(1, math.factorial(m))
        terms = {key: v for key, v in terms.items() if v != 0}
        if any(i < divide for i, _ in terms):
            raise ArithmeticError("the polynomial is not divisible by the requested power of x")
        out.append({(i - divide, j): v for (i, j), v in terms.items()})
    return out


def _rows(poly: dict) -> list[list[float]]:
    """Coefficients ``{(i, j): c}`` of ``x^i q^j`` as one list of ``q`` coefficients per power of ``x``."""
    rows = []
    for i in range(max(m for m, _ in poly) + 1):
        top = max((j for m, j in poly if m == i), default=-1)
        rows.append([float(poly.get((i, j), 0)) for j in range(top + 1)])
    return rows


def _combination(coefficients, powers: list[torch.Tensor]):
    """``sum_j coefficients[j] powers[j]`` over the non-zero coefficients (``None`` if there is none): one operation per term."""
    acc = None
    for c, p in zip(coefficients, powers):
        if c != 0.0:
            acc = p * c if acc is None else torch.add(acc, p, alpha=c)
    return acc


def _polynomial(rows: list[list[float]], x: torch.Tensor, qs: list[torch.Tensor]):
    """``sum_i x^i sum_j rows[i][j] q^j``: Horner in ``x``; ``qs = [q, q^2, ...]``."""
    acc = None
    for coefficients in reversed(rows):
        constant = coefficients[0] if coefficients else 0.0
        c = _combination(coefficients[1:], qs)
        if acc is None:
            acc = constant if c is None else (c if constant == 0.0 else c + constant)
            continue
        acc = acc * x if c is None else torch.addcmul(c, acc, x)
        if constant != 0.0:
            acc = acc + constant
    return acc


class SlaterTerms:
    """Shared pieces of one exponent pair and distance (see :class:`SlaterKernels`).

    ``s``, ``q`` (the shape of the exponents), ``x``, ``ex = e^{-x}``, ``C = e^{-x} C_k(w)``, ``S = e^{-x} S_k(w)``.
    """

    def __init__(self, s, q, x, ex, C, S) -> None:
        self.s, self.q, self.x, self.ex, self.C, self.S = s, q, x, ex, C, S
        self.qs = [q]  # powers of q, extended on demand

    def value(self, kernel: list[list[list[float]]]) -> torch.Tensor:
        """``e^{-x} [P0 + Pc C_k + Ps S_k]`` of one kernel given by its three coefficient lists (pointwise chain)."""
        for _ in range(max(len(row) for rows in kernel for row in rows) - 1 - len(self.qs)):
            self.qs.append(self.qs[-1] * self.q)
        p0, pc, ps = (_polynomial(rows, self.x, self.qs) for rows in kernel)
        return torch.addcmul(torch.addcmul(self.ex * p0, self.C, pc), self.S, ps)

    def values(self, table: torch.Tensor, dx: int, dq: int) -> torch.Tensor:
        """The same for a group of kernels stored as one table ``(dq + 1, (dx + 1) 3 kernels)``: ``(..., kernels)``.

        One matrix product gives the coefficients of the powers of ``x`` from the powers of ``q`` (the size of
        the exponents: no batch dimension when the exponents have none), then Horner in ``x`` on all kernels at once.
        """
        qs = [torch.ones_like(self.q), self.q]
        for _ in range(dq - 1):
            qs.append(qs[-1] * self.q)
        rows = (torch.stack(qs, dim=-1) @ table).unflatten(-1, (dx + 1, 3, -1)).unbind(-3)  # each (..., 3, kernels)
        x = self.x[..., None, None]
        acc = rows[dx]
        for i in range(dx - 1, -1, -1):
            acc = torch.addcmul(rows[i], acc, x)
        p0, pc, ps = acc.unbind(-2)
        return torch.addcmul(torch.addcmul(self.ex[..., None] * p0, self.C[..., None], pc), self.S[..., None], ps)


class SlaterKernels(nn.Module):
    """Two-centre kernels of unit Slater clouds ``g_a(r) = a^3/(8 pi) e^{-ar}``: Coulomb energy ``T``, overlap ``O``, their ladders.

    Variables (``R >= 0``; nothing below divides by ``a - b``, and only ``tau = 1/R - T`` divides by ``R``)::

        s = (a+b)/2,   x = s R,   q = ((a-b)/(a+b))^2,   w = q x^2 = ((a-b) R/2)^2

    Every kernel is a power of ``s`` times a combination of

    - ``value = e^{-x} [P0(x, q) + Pc(x, q) C_k(w) + Ps(x, q) S_k(w)]`` with polynomials ``P`` and the entire functions
      ``C_k(w) = sum_j w^j/(2j+2k)! = [cosh y - sum_{j<k} y^{2j}/(2j)!]/y^{2k}``,
      ``S_k(w) = sum_j w^j/(2j+2k+1)! = [sinh y - sum_{j<k} y^{2j+1}/(2j+1)!]/y^{2k+1}``, ``w = y^2``
      (series for small ``w``, otherwise the closed form, formed from ``e^{-aR}`` and ``e^{-bR}`` so that nothing overflows);
    - for the Coulomb kernels, the exponential tail ``E_n(x) = [1 - e^{-x} sum_{m<n} x^m/m!]/x^n = e^{-x} sum_m x^m/(m+n)!``
      (:meth:`tail`), the part ``1/R^n`` of the point-charge kernel with its small-``R`` cancellation done analytically.

    The polynomials are generated at construction by exact rational arithmetic from the closed forms of ``T`` and ``O``
    (:func:`_start_polynomials`; ladder rungs by the Euler-operator recurrence of :func:`_ladder_polynomials`), in ``x``
    and ``w``, then written in ``x`` and ``q`` and divided by the power of ``x`` of their prefactor (:func:`_reduced`: the
    division is exact term by term once ``C_2``, ``S_2`` are expanded to ``C_k``, ``S_k``). The same expression therefore
    holds at every ``R >= 0`` and every ``a, b > 0``: there is no small-``R`` series of the kernels; the only branches are
    inside the one-variable functions ``E_n``, ``C_k`` and ``S_k``.

    Two evaluations of ``value``. The single kernels used on every pair of clouds (:meth:`pair`, :meth:`full`,
    :meth:`derivatives`, :meth:`overlap_derivatives`) are pointwise chains with constant coefficients
    (:meth:`SlaterTerms.value`): nothing but the result is stored per element. The ladders (:meth:`coulomb`,
    :meth:`overlap`, :meth:`ladders`), used on the one multipolar cloud per atom, are one coefficient table per
    ladder (:meth:`SlaterTerms.values`): one matrix product and one Horner pass whatever the number of monomials
    (the fourth-order ladders have several hundred), with ``3 (dx + 1)`` coefficients per kernel and exponent pair in memory.
    """

    def __init__(self) -> None:
        super().__init__()
        coulomb, overlap = _start_polynomials()
        rungs_t = _ladder_polynomials(coulomb, (4, 6, 8, 10))  # G_m of f_m(T) = [c_m - e^{-x} G_m/(32 x^3)]/R^{2m+1}
        rungs_o = _ladder_polynomials(overlap, (6, 8, 10, 12))  # G_m of f_m(O) = e^{-x} G_m/(128 pi x^3 R^{3+2m})
        sign = (1, -1, 3, -15, 105)  # c_m = (-1)^m (2m-1)!!
        order = (1, 3, 5, 7, 8)  # c_m - e^{-x} G_m/(32 x^3) vanishes as x^order at x = 0

        def t(m: int, k: int) -> list[dict]:  # [G_m/(32 c_m x^3) - sum_{j<n} x^j/j!] / x^n
            return _reduced(rungs_t[m], k, 32 * sign[m], order[m] + 3, order[m])

        def o(m: int, k: int = 2) -> list[dict]:  # G_m / x^(6 + 2m); the last two rungs are R^2 f3 and R^4 f4
            return _reduced(rungs_o[m], k, 1, (6, 8, 10, 10, 10)[m])

        # T'' = 2 [1 - e^{-x} G_b/(32 x^3)]/R^3 with G_b = (1 - 3L/2 + L^2/2) G, L = D - x - 3 (docstring of derivatives)
        lg = _ladder_polynomials(coulomb, (3, 3))
        second = tuple(g - Fraction(3, 2) * l1 + Fraction(1, 2) * l2 for g, l1, l2 in zip(*lg))
        #: pointwise kernels, all with C_2 and S_2
        self.chains = {
            "screening": [_rows(p) for p in _reduced(coulomb, 2, 32, 3)],  # R (1/R - T)
            "coulomb": [_rows(p) for p in t(0, 2)],
            "overlap": [_rows(p) for p in o(0)],
            "first": [_rows(p) for p in t(1, 2)],  # T'/R
            "second": [_rows(p) for p in _reduced(second, 2, 32, 6, 3)],  # T''
            "overlap1": [_rows(p) for p in o(1)],
            "overlap2": [_rows(p) for p in o(2)],
        }
        #: ladder tables: name -> (k, highest powers of x and q)
        self.tables: dict[str, tuple[int, int, int]] = {}
        for name, k, kernels in (
            ("coulomb2", 3, [t(1, 3), t(2, 3)]),
            ("coulomb4", 4, [t(m, 4) for m in (1, 2, 3, 4)]),
            ("overlap2", 2, [o(m) for m in (0, 1, 2)]),
            ("overlap4", 3, [o(m, 3) for m in (0, 1, 2, 3, 4)]),  # k = 3: R^2 f3 and R^4 f4 vanish at x = 0 term by term
            ("both2", 3, [t(1, 3), t(2, 3), o(1, 3), o(2, 3)]),  # the rungs of :meth:`ladders`
            ("both4", 4, [t(m, 4) for m in (1, 2, 3, 4)] + [o(m, 4) for m in (1, 2, 3, 4)]),
        ):
            dx = max(i for kernel in kernels for p in kernel for i, _ in p)
            dq = max(j for kernel in kernels for p in kernel for _, j in p)
            table = torch.zeros(dq + 1, dx + 1, 3, len(kernels), dtype=torch.float64)
            for r, kernel in enumerate(kernels):
                for part, p in enumerate(kernel):
                    for (i, j), v in p.items():
                        table[j, i, part, r] = float(v)
            self.tables[name] = (k, dx, dq)
            self.register_buffer(f"table_{name}", table.reshape(dq + 1, -1), persistent=False)

    @staticmethod
    def tail(x: torch.Tensor, ex: torch.Tensor, n: int) -> torch.Tensor:
        """``E_n(x) = [1 - e^{-x} sum_{m<n} x^m/m!]/x^n``, ``x >= 0``, ``ex = e^{-x}``; ``n`` in :data:`TAIL_SERIES`.

        ``E_n(0) = 1/n!``, ``E_n -> 1/x^n``; lower orders follow from ``E_{n-1} = e^{-x}/(n-1)! + x E_n`` (positive terms).
        """
        x0, long, short = TAIL_SERIES[n]
        terms = long if x.dtype == torch.float64 else short
        series = _horner([1.0 / math.factorial(m + n) for m in range(terms)], x.clamp(max=x0))
        xc = x.clamp(min=x0)
        head = _horner([1.0 / math.factorial(m) for m in range(n)], xc) if n > 1 else 1.0
        return torch.where(x < x0, ex * series, (1.0 - ex * head) / xc**n)

    @staticmethod
    def terms(a: torch.Tensor, b: torch.Tensor, R: torch.Tensor, k: int = 2) -> SlaterTerms:
        """The shared pieces of the kernels of exponents ``a``, ``b`` at distance ``R >= 0``, with ``C_k`` and ``S_k``."""
        s = 0.5 * (a + b)
        d = 0.5 * (a - b)
        rho = d / s
        x = s * R
        y = d * R
        w = y * y
        ex, ea, eb = torch.exp(-x), torch.exp(-a * R), torch.exp(-b * R)
        w0, long, short = HYPERBOLIC_SERIES[k]
        terms = long if x.dtype == torch.float64 else short
        small = w < w0
        wz, ws = w.clamp(max=w0), w.clamp(min=w0)
        ys = torch.where(small, torch.ones_like(y), y)
        wk = ws**k
        c_big = (0.5 * (eb + ea) - ex * _horner([1.0 / math.factorial(2 * j) for j in range(k)], ws)) / wk
        s_big = (0.5 * (eb - ea) / ys - ex * _horner([1.0 / math.factorial(2 * j + 1) for j in range(k)], ws)) / wk
        powers = [wz]
        for _ in range(terms - 2):
            powers.append(powers[-1] * wz)
        c_ser = _combination([1.0 / math.factorial(2 * j + 2 * k) for j in range(1, terms)], powers) + 1.0 / math.factorial(2 * k)
        s_ser = _combination([1.0 / math.factorial(2 * j + 2 * k + 1) for j in range(1, terms)], powers) + 1.0 / math.factorial(2 * k + 1)
        return SlaterTerms(s, rho * rho, x, ex, torch.where(small, ex * c_ser, c_big), torch.where(small, ex * s_ser, s_big))

    def screening(self, terms: SlaterTerms, R: torch.Tensor) -> torch.Tensor:
        """``tau = 1/R - T = e^{-x} G_T/(32 x^3 R)``, ``R > 0``, formed directly: it decays with its relative accuracy."""
        return terms.value(self.chains["screening"]) / R

    def density_overlap(self, terms: SlaterTerms) -> torch.Tensor:
        """Overlap ``O = s^3 e^{-x} G_O/(128 pi x^6)`` of the two unit clouds, ``R >= 0``."""
        s = terms.s
        return s * s * s / (128.0 * math.pi) * terms.value(self.chains["overlap"])

    def pair(self, a: torch.Tensor, b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``tau = 1/R - T`` (``R > 0``) and the overlap ``O`` of two unit clouds of exponents ``a``, ``b``."""
        terms = self.terms(a, b, R)
        return self.screening(terms, R), self.density_overlap(terms)

    def full(self, a: torch.Tensor, b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Coulomb energy ``T = s [E_1(x) - value]`` and overlap ``O`` of two unit clouds, ``R >= 0``."""
        terms = self.terms(a, b, R)
        return terms.s * (self.tail(terms.x, terms.ex, 1) - terms.value(self.chains["coulomb"])), self.density_overlap(terms)

    def derivatives(self, a: torch.Tensor, b: torch.Tensor, R: torch.Tensor, order: int = 2) -> tuple[torch.Tensor, ...]:
        """``T'(R)/R`` and, with ``order = 2``, ``T''(R)`` of the Coulomb energy ``T(R; a, b)``, ``R >= 0``.

        With ``F = 1 - R T = e^{-x} G/(32 x^3)`` and the Euler operator ``D = R d/dR = x d/dx + y d/dy``::

            T'/R = -(1 - F + DF)/R^3 = -[1 - e^{-x} G_a/(32 x^3)]/R^3,          G_a = (1 - L) G
            T''  = (2 - 2F + 3DF - D^2F)/R^3 = 2 [1 - e^{-x} G_b/(32 x^3)]/R^3,  G_b = (1 - 3L/2 + L^2/2) G

        ``L = D - x - 3`` acts on ``G = P0 + Pc C2 + Ps S2`` through ``y C2' = 1/6 + w S2 - 4 C2`` and
        ``y S2' = C2 - 5 S2``. Both brackets are ``x^3 [E_3(x) - value]``, so ``T'/R = -s^3 [E_3 - value_a]`` and
        ``T'' = 2 s^3 [E_3 - value_b]``: differences of numbers of the same order at every ``x`` (at ``x = 0``:
        ``1/6`` and ``1/6 -+ (1-q)^3/48, /96``). At ``R = 0`` both equal ``-a^3 b^3/(6 (a+b)^3)``.
        """
        terms = self.terms(a, b, R)
        e3 = self.tail(terms.x, terms.ex, 3)
        s3 = terms.s * terms.s * terms.s
        first = -s3 * (e3 - terms.value(self.chains["first"]))
        if order == 1:
            return (first,)
        return first, 2.0 * s3 * (e3 - terms.value(self.chains["second"]))

    def overlap_derivatives(self, a: torch.Tensor, b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``f1 = O'/R`` and ``f2 = ((1/R) d/dR)^2 O`` of the overlap ``O(R; a, b)``, ``R >= 0`` (pointwise chains)."""
        terms = self.terms(a, b, R)
        s3 = terms.s * terms.s * terms.s / (128.0 * math.pi)
        s5 = s3 * terms.s * terms.s
        return s5 * terms.value(self.chains["overlap1"]), s5 * terms.s * terms.s * terms.value(self.chains["overlap2"])

    def coulomb(self, a: torch.Tensor, b: torch.Tensor, R: torch.Tensor, order: int = 4) -> tuple[torch.Tensor, ...]:
        """Ladder ``f_m = ((1/R) d/dR)^m T`` of ``T(R; a, b)``, ``R >= 0``, all finite at ``R = 0`` (one table).

        ``order = 2``: ``(f1, f2)``; ``4``: ``(f1, f2, R^2 f3, R^4 f4)``. ``f1 = T'/R``, ``R^2 f2 = T'' - T'/R``.
        ``f_m = c_m s^{2m+1} x^{n-2m-1} [E_n(x) - value_m]``, ``c_m = (-1)^m (2m-1)!!``, ``n = 3, 5, 7, 8``
        (``T`` has its first odd power at ``R^7``, so ``f4 ~ 1/R``; ``R^4 f4`` is what enters).
        """
        name = f"coulomb{order}"
        k, dx, dq = self.tables[name]
        terms = self.terms(a, b, R, k)
        return self._coulomb(terms.s, terms.x, terms.ex, terms.values(self.get_buffer(f"table_{name}"), dx, dq), order)

    def _coulomb(self, s: torch.Tensor, x: torch.Tensor, ex: torch.Tensor, value: torch.Tensor, order: int) -> tuple[torch.Tensor, ...]:
        """The Coulomb rungs from their ``value`` ``(..., order)``: the tails and the powers of ``s`` and ``x``."""
        top = 5 if order == 2 else 8
        tails = {top: self.tail(x, ex, top)}
        for n in range(top - 1, 2, -1):
            tails[n] = ex / math.factorial(n) + x * tails[n + 1]
        s3 = s * s * s
        s5 = s3 * s * s
        out = [-s3 * (tails[3] - value[..., 0]), 3.0 * s5 * (tails[5] - value[..., 1])]
        if order == 4:
            x2 = x * x
            out += [-15.0 * s5 * x2 * (tails[7] - value[..., 2]), 105.0 * s5 * x2 * x * (tails[8] - value[..., 3])]
        return tuple(out)

    def overlap(self, a: torch.Tensor, b: torch.Tensor, R: torch.Tensor, order: int = 4) -> tuple[torch.Tensor, ...]:
        """Ladder of the overlap ``O(R; a, b)``, ``R >= 0``, all finite at ``R = 0`` (one table).

        ``order = 2``: ``(O, f1, f2)``; ``4``: ``(O, f1, f2, R^2 f3, R^4 f4)`` (``O`` has its first odd power at ``R^5``).
        ``f_m = s^{3+2m} e^{-x} G_m/(128 pi x^{6+2m})``: no tail, the exponential forms are exact polynomials in ``x``.
        """
        name = f"overlap{order}"
        k, dx, dq = self.tables[name]
        terms = self.terms(a, b, R, k)
        value = terms.values(self.get_buffer(f"table_{name}"), dx, dq)
        s = terms.s
        s3 = s * s * s / (128.0 * math.pi)
        s5 = s3 * s * s
        s7 = s5 * s * s
        out = [s3 * value[..., 0], s5 * value[..., 1], s7 * value[..., 2]]
        if order == 4:
            out += [s7 * value[..., 3], s7 * value[..., 4]]
        return tuple(out)

    def ladders(self, a: torch.Tensor, b: torch.Tensor, R: torch.Tensor, soften: torch.Tensor, order: int = 4):
        """:meth:`coulomb` at ``(a, b)`` and the rungs ``f1, ...`` of :meth:`overlap` at ``(soften a, soften b)``, in one pass.

        The two exponent sets are stacked, so the shared pieces and the table product are evaluated once
        (both ladders with ``C_k``, ``S_k`` of the Coulomb ladder). Returns the two tuples.
        """
        name = f"both{order}"
        k, dx, dq = self.tables[name]
        scale = torch.stack([torch.ones_like(soften), soften]).reshape((2,) + (1,) * R.dim())
        terms = self.terms(scale * a, scale * b, R, k)
        value = terms.values(self.get_buffer(f"table_{name}"), dx, dq)
        s = terms.s[1]
        s5 = s * s * s * s * s / (128.0 * math.pi)
        s7 = s5 * s * s
        overlap = [s5 * value[1, ..., order], s7 * value[1, ..., order + 1]]
        if order == 4:
            overlap += [s7 * value[1, ..., 6], s7 * value[1, ..., 7]]
        return self._coulomb(terms.s[0], terms.x[0], terms.ex[0], value[0], order), tuple(overlap)

    def potential(self, b: torch.Tensor, R: torch.Tensor, order: int = 2) -> tuple[torch.Tensor, ...]:
        """``V'/R`` and, with ``order = 2``, ``V'' - V'/R`` of the potential ``V`` of a unit cloud, ``R >= 0``.

        ``V'/R = -b^3 E_3(t)``, ``V'' - V'/R = 3 b^3 t E_4(t)``, ``t = bR`` (``-b^3/6`` and ``0`` at ``R = 0``).
        """
        t = b * R
        e = torch.exp(-t)
        b3 = b * b * b
        if order == 1:
            return (-b3 * self.tail(t, e, 3),)
        e4 = e / 24.0 + t * self.tail(t, e, 5)
        return -b3 * (e / 6.0 + t * e4), 3.0 * b3 * t * e4

    _shared: dict = {}

    @classmethod
    def shared(cls, like: torch.Tensor) -> "SlaterKernels":
        """The instance of the dtype and device of ``like`` (for calls outside a model, which owns its own)."""
        key = (like.dtype, like.device)
        if key not in cls._shared:
            cls._shared[key] = cls().to(device=like.device, dtype=like.dtype)
        return cls._shared[key]


def slater_potential(b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Potential ``V`` of a unit Slater cloud ``b^3/(8 pi) e^{-br}`` at distance ``R >= 0`` and ``dV/dR``.

    ``V = b [e^{-t}/2 + t E_2(t)]``, ``dV/dR = -b^2 t E_3(t)``, ``t = bR``.
    """
    t = b * R
    e = torch.exp(-t)
    e3 = SlaterKernels.tail(t, e, 3)
    return b * (0.5 * e + t * (0.5 * e + t * e3)), -b * b * t * e3


def slater_potential_screening(b: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """``v = 1/R - V = e^{-bR} (1 + bR/2)/R``: what the cloud potential lacks of a point charge's, ``R > 0``.

    Formed directly (not as the difference), so it keeps its relative accuracy at large ``R``.
    """
    t = b * R
    return torch.exp(-t) * (1.0 + 0.5 * t) / R


def slater_potential_derivatives(b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``V'(R)/R`` and ``V''(R)`` of :func:`slater_potential`, ``R >= 0`` (both ``-b^3/6`` at ``R = 0``)."""
    v1, v2 = SlaterKernels.shared(R).potential(b, R)
    return v1, v1 + v2


def slater_pair(a: torch.Tensor, b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Coulomb energy ``T`` and overlap ``O`` of two unit Slater clouds, exponents ``a``, ``b``, distance ``R >= 0``."""
    return SlaterKernels.shared(R).full(a, b, R)


def slater_pair_screening(a: torch.Tensor, b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``tau = 1/R - T`` and the overlap ``O`` of :func:`slater_pair`, ``R > 0``."""
    return SlaterKernels.shared(R).pair(a, b, R)


def slater_pair_derivatives(a: torch.Tensor, b: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``T'(R)/R`` and ``T''(R)`` of the Coulomb energy ``T(R; a, b)`` of :func:`slater_pair`, ``R >= 0``.

    At ``R = 0`` both equal ``-a^3 b^3/(6 (a+b)^3)``.
    """
    return SlaterKernels.shared(R).derivatives(a, b, R)


def slater_onsite(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``T(0; a, b) = ab (a^2 + 3ab + b^2) / (2 (a+b)^3)``: Coulomb energy of two concentric unit clouds."""
    return a * b * (a * a + 3.0 * a * b + b * b) / (2.0 * (a + b) ** 3)


class SlaterField:
    """Two-centre kernels of one batch of geometries and exponents, and the energies built on them.

    Args:
        y: ``x_j - x_i`` [bohr] ``(B, n, n, 3)``.
        zv: Core charges ``(n,)``.
        b: Cloud exponents [1/bohr] ``(B, n, K)``.
        c: Exponents of the dipole clouds [1/bohr] ``(B, n)`` or ``(1, n)``; ``None``: no dipole
            kernels (:meth:`dipole_energy` and :meth:`field` are then unavailable).
        kernels: The kernel tables in the dtype and on the device of ``y`` (a model passes its own);
            ``None``: :meth:`SlaterKernels.shared`.

    Atomic units throughout. ``mask`` is the off-diagonal ``(n, n)``; the
    diagonal is evaluated at a dummy distance and multiplied by zero.
    """

    def __init__(self, y: torch.Tensor, zv: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None = None, kernels: SlaterKernels | None = None) -> None:
        kernels = SlaterKernels.shared(y) if kernels is None else kernels
        n, K = y.shape[1], b.shape[-1]
        eye = torch.eye(n, dtype=y.dtype, device=y.device)
        self.mask = 1.0 - eye
        self.R = (y.square().sum(-1) + eye).sqrt()  # (B, n, n), 1 on the diagonal
        self.y = y
        self.u = y / self.R[..., None]
        self.zv, self.b = zv, b
        R4 = self.R[..., None]
        m3 = self.mask[..., None]
        # The kernels that are symmetric under the exchange of the two atoms are evaluated on the P = n (n - 1)/2
        # pairs i < j and gathered into (n, n): slot[i, j] is the pair of (i, j), P + pair for i > j, 2 P (a zero) for i = j.
        iu, ju = torch.triu_indices(n, n, 1, device=y.device)
        count = torch.arange(iu.shape[0], device=y.device)
        slot = torch.full((n, n), 2 * iu.shape[0], device=y.device)
        slot[iu, ju] = count
        slot[ju, iu] = count + iu.shape[0]
        self.iu, self.ju, self.slot = iu, ju, slot
        self.Rp = Rp = self.R[:, iu, ju]  # (B, P)
        # Screening functions: the potential at atom i of unit cloud l of atom j is 1/R - v[i, j, l], the
        # Coulomb energy of clouds k of i and l of j is 1/R - tau[i, j, k, l]. The energies are written with the
        # point charges q = Z - N and these two, so the 1/R parts of core and cloud are never subtracted.
        self.v = slater_potential_screening(b[:, None, :, :], R4) * m3
        tau, O = kernels.pair(b[:, iu, :, None], b[:, ju, None, :], Rp[..., None, None])  # (B, P, k, l)
        self.tau, self.O = self.dense(tau, tau.transpose(-1, -2)), self.dense(O, O.transpose(-1, -2))  # (B, i, j, k, l)
        self.T0 = slater_onsite(b[:, :, :, None], b[:, :, None, :])  # (B, n, K, K)
        if c is not None:
            ci = c[:, :, None]  # exponent of the dipole cloud of atom i of the pair (i, j)
            self.dV = kernels.potential(ci, self.R, 1)[0] * self.mask  # V'(R_ij; c_i) / R_ij: dipole cloud i, core j
            self.dT = kernels.derivatives(ci[..., None], b[:, None, :, :], R4, 1)[0] * m3  # T'(R_ij; c_i, b_jl) / R_ij
            f1, f2 = kernels.coulomb(c[:, iu], c[:, ju], Rp, 2)  # the two dipole clouds: (B, P)
            both = torch.stack([f1, Rp * Rp * f2], dim=-1)
            both = self.dense(both, both)
            self.D1, self.D2 = both[..., 0], both[..., 1]  # T'/R and T'' - T'/R = R^2 f2 at (c_i, c_j)
            self.self_dipole = c**3 / 96.0  # 1/2 of the R -> 0 limit c^3/48 of the dipole-dipole kernel

    def restrict(self, pairs: torch.Tensor, moments: bool) -> None:
        """Keep the two-centre Coulomb terms of the pairs with ``pairs = 1`` only ``(n, n)``; the overlap is untouched."""
        self.mask = self.mask * pairs
        self.v = self.v * pairs[..., None]
        self.tau = self.tau * pairs[..., None, None]
        if moments:
            self.dV, self.dT = self.dV * pairs, self.dT * pairs[..., None]
            self.D1, self.D2 = self.D1 * pairs, self.D2 * pairs

    def dense(self, upper: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
        """``(B, P, ...)`` values of the pairs ``i < j`` and of their mirror images ``j, i`` as ``(B, n, n, ...)``, zero diagonal."""
        return torch.cat([upper, lower, torch.zeros_like(upper[:, :1])], dim=1)[:, self.slot]

    def potential(self, pop: torch.Tensor, charge: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``dE/dN_ik`` of the charge part ``(B, n, K)``, two-centre terms times ``weight`` ``(B, n, n)``.

        ``charge`` is ``Z - sum_k N_k`` ``(B, n)``. ``weight = mask`` gives the derivative of :meth:`charge_energy`:
        ``-sum_j [q_j/R - Z_j v_jik + sum_l N_jl tau_ijkl] - Z_i b_ik/2 + sum_l T0_ikl N_il``.
        """
        point = -torch.einsum("bij,bj->bi", weight * self.mask / self.R, charge)[..., None]
        core = torch.einsum("bij,j,bjik->bik", weight, self.zv, self.v)
        cloud = -torch.einsum("bij,bijkl,bjl->bik", weight, self.tau, pop)
        onsite = -0.5 * self.zv[:, None] * self.b + torch.einsum("bikl,bil->bik", self.T0, pop)
        return point + core + cloud + onsite

    def pair_energy(self, pop: torch.Tensor, charge: torch.Tensor) -> torch.Tensor:
        """Two-centre Coulomb energy of cores and clouds ``(B,)`` [Hartree]; ``charge`` is ``Z - sum_k N_k`` ``(B, n)``.

        ``1/2 sum q_i q_j/R + sum Z_i N_jl v_ijl - 1/2 sum N_ik N_jl tau_ijkl`` over ``i != j``: equal to
        ``1/2 sum Z_i Z_j/R - sum Z_i N_jl V + 1/2 sum N_ik N_jl T`` with ``V = 1/R - v``, ``T = 1/R - tau``.
        """
        point = 0.5 * torch.einsum("bi,bij,bj->b", charge, self.mask / self.R, charge)
        core = torch.einsum("i,bijl,bjl->b", self.zv, self.v, pop)
        return point + core - 0.5 * torch.einsum("bik,bijkl,bjl->b", pop, self.tau, pop)

    def onsite_energy(self, pop: torch.Tensor) -> torch.Tensor:
        """One-centre Coulomb energy ``sum_i [-Z_i N_ik b_ik/2 + N_ik N_il T0_ikl/2]`` ``(B,)`` [Hartree]."""
        lin = -0.5 * self.zv[:, None] * self.b
        return (pop * (lin + 0.5 * torch.einsum("bikl,bil->bik", self.T0, pop))).sum((1, 2))

    def onsite_difference(self, pop0: torch.Tensor, dpop: torch.Tensor, b0: torch.Tensor, db: torch.Tensor) -> torch.Tensor:
        """:meth:`onsite_energy` at ``pop0 + dpop`` minus its value at populations ``pop0`` and exponents ``b0`` ``(B,)``.

        ``self.b`` must be ``b0 + db``. Formed from the differences, never by subtracting the two
        totals (about 100 Hartree per dimer), so it keeps its digits in float32::

            dE = sum_k [dN_k L_k + N0_k dL_k] + 1/2 sum_kl [(dN_k N_l + N0_k dN_l) T0_kl + N0_k N0_l dT0_kl]
            L = -Z b/2,  T0(a, b) = s g(q),  s = (a+b)/2,  q = rho^2,  rho = (a-b)/(a+b),  g = (1-q)(5-q)/16
            dT0 = ds g(q) + s0 dq (q + q0 - 6)/16,   dq = (rho + rho0) 2 (da b0 - a0 db)/((a+b)(a0+b0))

        Args:
            pop0: Reference cloud populations ``(n, K)`` or ``(B, n, K)``; dpop: ``N - N0`` ``(B, n, K)``;
            b0: Reference exponents ``(n, K)``; db: ``b - b0`` ``(B, n, K)``.
        """
        pop0 = pop0.expand_as(dpop)
        pop = pop0 + dpop
        half = -0.5 * self.zv[:, None]
        lin = (dpop * (half * self.b) + pop0 * (half * db)).sum((1, 2))
        a, c, a0, c0 = self.b[..., :, None], self.b[..., None, :], b0[..., :, None], b0[..., None, :]
        da, dc = db[..., :, None], db[..., None, :]
        rho, rho0 = (a - c) / (a + c), (a0 - c0) / (a0 + c0)
        q, q0 = rho * rho, rho0 * rho0
        dq = (rho + rho0) * 2.0 * (da * c0 - a0 * dc) / ((a + c) * (a0 + c0))
        dT0 = 0.5 * (da + dc) * (1.0 - q) * (5.0 - q) / 16.0 + 0.5 * (a0 + c0) * dq * (q + q0 - 6.0) / 16.0
        mixed = torch.einsum("bik,bikl,bil->b", dpop, self.T0, pop) + torch.einsum("bik,bikl,bil->b", pop0, self.T0, dpop)
        return lin + 0.5 * (mixed + torch.einsum("bik,bikl,bil->b", pop0, dT0, pop0))

    def charge_energy(self, pop: torch.Tensor) -> torch.Tensor:
        """Coulomb energy of cores and clouds, on-site terms included ``(B,)`` [Hartree]."""
        return self.pair_energy(pop, self.zv - pop.sum(-1)) + self.onsite_energy(pop)

    def cloud_field(self, pop: torch.Tensor) -> torch.Tensor:
        """``g_ij = Z_j V'(R; c_i)/R - sum_l N_jl T'(R; c_i, b_jl)/R`` ``(B, i, j)``.

        ``g_ij y_ij`` is the field of core and clouds of atom j averaged over the dipole cloud of atom i.
        """
        return self.zv * self.dV - torch.einsum("bijl,bjl->bij", self.dT, pop)

    def dipole_energy(self, pop: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """Slater dipole clouds with cores and clouds, with each other, and their self-energy ``(B,)`` [Hartree]."""
        ai = (mu[:, :, None] * self.u).sum(-1)  # mu_i . u_ij
        bj = (mu[:, None] * self.u).sum(-1)  # mu_j . u_ij
        dd = (mu[:, :, None] * mu[:, None]).sum(-1)
        charge = -(self.cloud_field(pop) * self.R * ai).sum((1, 2))
        pair = -0.5 * (self.D1 * dd + self.D2 * ai * bj).sum((1, 2))
        return charge + pair + (self.self_dipole * mu.square().sum(-1)).sum(-1)

    def overlap(self, pop: torch.Tensor) -> torch.Tensor:
        """Density overlap ``S_ij`` of the valence clouds ``(B, n, n)`` [bohr^-3], zero diagonal."""
        return torch.einsum("bik,bijkl,bjl->bij", pop, self.O, pop)

    def field(self, pop: torch.Tensor, mu: torch.Tensor | None, pairs: torch.Tensor) -> torch.Tensor:
        """Field averaged over the dipole cloud of every atom, from the atoms selected by ``pairs`` ``(n, n)``: ``(B, n, 3)``.

        ``-mu_i . F_i`` summed over ``i`` with ``pairs = mask`` is the two-centre part of
        :meth:`dipole_energy` (its dipole-dipole part counted twice).
        """
        f = (pairs * self.cloud_field(pop))[..., None] * self.y
        if mu is not None:
            bj = (mu[:, None] * self.u).sum(-1)
            f = f + (pairs * self.D1)[..., None] * mu[:, None] + (pairs * self.D2 * bj)[..., None] * self.u
        return f.sum(2)


class Seam(Potential):
    """See the module docstring.

    Args:
        clouds: Slater clouds per atom (1 or 2).
        channels: Moment channels ``C`` per ``l``.
        radial: Gaussian radial functions.
        hidden: MLP width.
        r_cut: Range of the network and of the charge response [Å].
        electrostatics: ``E_elst`` and the response rounds.
        dipoles: Atomic Slater dipole clouds in ``E_elst`` (and in the induction field).
        exchange: ``E_exch``.
        exch_all: Overlap repulsion on every pair ``i != j`` instead of inter-fragment pairs.
        response: Response rounds of the populations (0: electronegativity only).
        induction: Direct polarization energy (not validated).
        max_fragments: Fragment ids the constraint holds.
        tensor_messages: Rounds after the first also receive the neighbours' vector and tensor moments of
            the round before (Cartesian equivariant passing, :meth:`_round`).
        rounds: Network rounds (2: the original network; each further round repeats round 2).
        cubic: Add ``tr(M2^3)`` and ``|M2.M1|^2`` per channel to the invariants of every round.
        roles: Species codes are the chemical roles of ``data.ROLES`` (selects the width priors).
        scale: Energy scale of the atom-energy head [eV].
        mu_max: Bound of the atomic dipole [e Å].
    """

    def __init__(
        self,
        *,
        clouds: int = 2,
        channels: int = 6,
        radial: int = 8,
        hidden: int = 64,
        r_cut: float = 5.0,
        electrostatics: bool = True,
        dipoles: bool = True,
        exchange: bool = True,
        exch_all: bool = False,
        elst_all: bool = True,
        flat_onsite: bool = False,
        messages: bool = False,
        tensor_messages: bool = False,
        rounds: int = 2,
        cubic: bool = False,
        response: int = 1,
        induction: bool = False,
        max_fragments: int = 2,
        roles: bool = False,
        scale: float = 1.0,
        mu_max: float = 1.0,
        dtype: torch.dtype = torch.float32,
        wrt=(),
    ) -> None:
        super().__init__()
        if clouds not in (1, 2):
            raise ValueError("clouds must be 1 or 2")
        C, K = channels, clouds
        self.C, self.K, self.r_cut, self.scale = C, K, r_cut, scale
        self.electrostatics, self.dipoles, self.exchange, self.exch_all = electrostatics, dipoles, exchange, exch_all
        self.flat_onsite = flat_onsite
        self.elst_all = elst_all  # False: two-centre Coulomb terms between fragments only (on-site terms stay)
        self.response, self.induction, self.max_fragments = response, induction, max_fragments
        self.mu_max = mu_max / BOHR  # e bohr
        ninv = C + 3 * C * C
        self.register_buffer("center", torch.linspace(0.5, r_cut, radial), persistent=False)
        self.gauss = (r_cut - 0.5) / (radial - 1)  # width of the radial Gaussians [Å]
        self.register_buffer("valence", torch.tensor(VALENCE), persistent=False)
        self.embed = nn.Embedding(NUM_SPECIES, 16)
        self.source = nn.Embedding(NUM_SPECIES, C)  # round-1 neighbour scalars
        self.mix = nn.Linear(hidden, C)  # round-2 neighbour scalars
        self.messages = messages
        if messages:
            self.proj = nn.Parameter(0.5 * torch.randn(2, C))
        self.radial = nn.Parameter(torch.randn(2, 3, C, radial) / math.sqrt(radial))  # round, l, channel, k
        self.inv_scale = nn.Parameter(torch.zeros(2, ninv))
        silu = nn.SiLU
        self.feat1 = nn.Sequential(nn.Linear(16 + ninv, hidden), silu(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, hidden))
        self.feat2 = nn.Sequential(nn.Linear(hidden + ninv, hidden), silu(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, hidden))
        # Extended network (every option off: nothing below is created and ``energy`` takes the original path).
        if rounds < 2:
            raise ValueError("rounds must be >= 2")
        self.tensor_messages, self.rounds, self.cubic = tensor_messages, rounds, cubic
        self.extended = tensor_messages or cubic or rounds != 2
        if self.extended:
            # orthonormal basis E_m (5, 3, 3) of the symmetric traceless tensors (see _round)
            e = torch.zeros(5, 3, 3, dtype=torch.float64)
            e[0, 0, 1] = e[0, 1, 0] = e[1, 1, 2] = e[1, 2, 1] = e[3, 0, 2] = e[3, 2, 0] = e[4, 0, 0] = math.sqrt(0.5)
            e[4, 1, 1] = -math.sqrt(0.5)
            e[2, 0, 0] = e[2, 1, 1] = -1.0 / math.sqrt(6.0)
            e[2, 2, 2] = 2.0 / math.sqrt(6.0)
            self.register_buffer("sym_basis", e, persistent=False)
            nx = 2 * C if cubic else 0  # cubic invariants
            nt = 7 * C if tensor_messages else 0  # cross invariants with the atom's moments of the round before
            self.radial = nn.Parameter(torch.randn(rounds, 3, C, radial) / math.sqrt(radial))
            self.inv_scale = nn.Parameter(torch.zeros(rounds, ninv))
            # log scales of the extra invariants, cubic first: fixed starting constants
            self.inv_scale_x = nn.Parameter(torch.zeros(rounds, nx + nt))
            if cubic:
                with torch.no_grad():
                    self.inv_scale_x[:, C : 2 * C] = math.log(QUARTIC)
            self.feat1 = nn.Sequential(nn.Linear(16 + ninv + nx, hidden), silu(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, hidden))
            later = lambda: nn.Sequential(nn.Linear(hidden + ninv + nx + nt, hidden), silu(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, hidden))
            self.feat2 = later()
            self.feat_more = nn.ModuleList(later() for _ in range(rounds - 2))
            self.mix_more = nn.ModuleList(nn.Linear(hidden, C) for _ in range(rounds - 2))
            if messages:
                self.proj_more = nn.Parameter(0.5 * torch.randn(rounds - 2, 2, C))
            if tensor_messages:
                # per later round: channel mixing of the neighbour's vectors / tensors (passing) and of the atom's
                # own previous vectors / tensors (cross invariants); identity plus noise, times the fixed scales
                eye_c = torch.eye(C)
                self.pass_mix = nn.Parameter(eye_c + 0.3 * torch.randn(rounds - 1, 2, C, C) / math.sqrt(C))
                self.cross_mix = nn.Parameter(eye_c + 0.3 * torch.randn(rounds - 1, 2, C, C) / math.sqrt(C))
                self.gate = nn.ModuleList(nn.Linear(hidden, 2 * C) for _ in range(rounds - 1))  # invariant gates of V_j, T_j
                for gate in self.gate:
                    nn.init.ones_(gate.bias)
                self.radial_t = nn.Parameter(torch.randn(rounds - 1, 11, C, radial) / math.sqrt(radial))
        self.atom = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, 1))
        # chi, softness, K split logits, K width shifts, C dipole coefficients; zero: the model starts on the priors
        self.density = nn.Linear(hidden, 2 + 2 * K + C)
        nn.init.zeros_(self.density.weight)
        nn.init.zeros_(self.density.bias)
        # Priors (species, K): constants. The learnable species parameters are shifts from them, zero at the start,
        # so the differences from the reference atom below are formed without cancellation.
        width = torch.tensor(WIDTH_ROLE if roles else WIDTH_ELEMENT, dtype=torch.float64)[:, None] * torch.tensor([1.0, 0.6][:K], dtype=torch.float64)
        split = torch.tensor([0.9, 0.1][:K], dtype=torch.float64).repeat(NUM_SPECIES, 1)
        split = split / split.sum(-1, keepdim=True)
        self.register_buffer("ref_width", width, persistent=False)
        self.register_buffer("ref_split", split, persistent=False)
        zv = torch.tensor(VALENCE, dtype=torch.float64)
        pop = zv[:, None] * split
        onsite = (pop * (-0.5 * zv[:, None] * width + 0.5 * (slater_onsite(width[:, :, None], width[:, None, :]) * pop[:, None, :]).sum(-1))).sum(-1)
        #: on-site Coulomb energy of the reference atom of each species [eV]; ``graphs.energy`` excludes it
        self.register_buffer("onsite_ref", HARTREE * onsite, persistent=False)
        # First derivatives of the on-site energy at the reference atom [Hartree]: d/dN_k and d/db_k, (species, K).
        # With ``flat_onsite`` they are subtracted (times dN, db), so a population or width change costs only its
        # second-order on-site energy; the linear part (about -Z b/2 per electron, hundreds of eV, a crude
        # electronegativity of the model density) is left to the network's chi and to the atom energy.
        with torch.enable_grad():
            n0 = (torch.tensor(VALENCE, dtype=width.dtype)[:, None] * split).detach().clone().requires_grad_(True)
            w0 = width.detach().clone().requires_grad_(True)
            zc = torch.tensor(VALENCE, dtype=width.dtype)[:, None]
            e0 = (-0.5 * zc * n0 * w0).sum() + 0.5 * torch.einsum("sk,skl,sl->", n0, slater_onsite(w0[:, :, None], w0[:, None, :]), n0)
            gn, gb = torch.autograd.grad(e0, (n0, w0))
        self.register_buffer("onsite_dn", gn.to(dtype), persistent=False)
        self.register_buffer("onsite_db", gb.to(dtype), persistent=False)
        self.width_shift = nn.Parameter(torch.zeros(NUM_SPECIES, K))  # log(b / prior) at zero network output
        self.split_shift = nn.Parameter(torch.zeros(NUM_SPECIES, K))  # logits relative to the prior split
        self.dipole_shift = nn.Parameter(torch.zeros(NUM_SPECIES))  # dipole-cloud exponent: prior * 2^tanh(.)
        self.raw_soft = nn.Parameter(torch.tensor(math.log(math.expm1(0.1))))  # softplus -> 0.1 / Hartree
        self.raw_K = nn.Parameter(torch.full((NUM_SPECIES, NUM_SPECIES), math.log(math.expm1(5.13))))
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(math.expm1(0.93))))
        self.raw_pol = nn.Parameter(torch.log(torch.expm1(torch.tensor(POLARIZABILITY))))
        self.kernels = SlaterKernels()
        self.to(dtype)
        self.offset = nn.Parameter(torch.zeros(NUM_SPECIES, dtype=dtype))  # per-species energy origin [eV]
        self._derivative = Derivative(self.energy, wrt=wrt)

    # ----------------------------------------------------------------- network

    def _invariants(self, k: int, basis, u, uu, s):
        """Round ``k`` invariants ``(B, n, C + 3 C^2)`` and the vector moments ``(B, n, C, 3)``.

        Args:
            basis: ``phi_k(r_ij)`` times cutoff and mask ``(B, n, n, radial)``; u: ``(B, n, n, 3)``;
            uu: traceless ``u u`` ``(B, n, n, 3, 3)``; s: neighbour scalars ``(B, n, C)``.
        """
        g = torch.einsum("bijk,lck->lbijc", basis, self.radial[k]) * (s[:, None] if s.dim() == 3 else s)
        m0 = g[0].sum(2)
        m1 = torch.einsum("bijc,bija->bica", g[1], u)
        m2 = torch.einsum("bijc,bijad->bicad", g[2], uu)
        g1 = torch.einsum("bnca,bnka->bnck", m1, m1).flatten(-2)
        g2 = torch.einsum("bncad,bnkad->bnck", m2, m2).flatten(-2)
        g3 = torch.einsum("bnca,bnkad,bncd->bnck", m1, m2, m1).flatten(-2)
        inv = torch.cat([m0, g1, g2, g3], dim=-1) * torch.exp(self.inv_scale[k])
        return torch.asinh(inv), m1, m2

    @staticmethod
    def _radial(basis: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Radial functions ``R_tc(r_ij) = sum_k W_tck phi_k(r_ij)``: ``(B, n, n, K), (T, C, K) -> T`` arrays ``(B, n, n, C)``.

        One matrix product; the functions are slices of its result (``unbind``, so their gradients are
        gathered by one ``stack`` and go back through one matrix product).
        """
        t, c, k = weight.shape
        return (basis.reshape(-1, k) @ weight.reshape(t * c, k).t()).view(*basis.shape[:-1], t, c).unbind(-2)

    def _round(self, k: int, basis, u, uu, ub, s, h, v1, v2):
        """Round ``k`` of the extended network: invariants ``(B, n, .)`` and the moments ``(B, n, C, 3)``, ``(B, n, C, 5)``.

        ``s`` are the neighbour scalars ``(B, n, C)`` or pair scalars ``(B, n, n, C)``; ``h`` the atom features
        and ``v1``, ``v2`` the vector / traceless tensor moments of the round before (``None`` in round 0).
        ``uu`` ``(B, n, n, 5)`` is the traceless ``u u`` and ``ub`` ``(B, n, n, 5, 3)`` its factor ``E_m.u`` (below).

        With ``tensor_messages`` (``k >= 1``) atom ``j`` sends ``V_jc = a_jc sum_c' A_cc' v1_jc'`` and
        ``T_jc = a'_jc sum_c' A'_cc' v2_jc'`` (``a, a' = Linear(h_j)`` invariant gates). With ``p1 = u.V_j``,
        ``q = T_j.u``, ``p2 = u.T_j.u`` and one radial function per term (``radial_t``, 11 kinds), summed over ``j``::

            M0 += R p1 + R p2
            M1 += (R p1 + R p2) u + R V_j + R q
            M2 += (R p1 + R p2)(u u - 1/3) + R T_j + sym0(R u V_j^T + R u q^T)

        ``sym0`` is the symmetric traceless part. These are all couplings of ``V_j`` (``l = 1``) and ``T_j``
        (``l = 2``) with ``Y_L(u)``, ``L <= 4``, to rank ``<= 2`` that need no Levi-Civita tensor, so every rank-1
        feature is a polar vector, every rank-2 feature a true tensor, and every full contraction below is a
        true scalar (no pseudo-scalars: the energy is reflection invariant by construction).
        Extra invariants, per channel, with ``X = B v1_i``, ``Y = B' v2_i`` the atom's own previous moments::

            X.M1,  Y:M2,  M1.M2.X,  X.M2.X,  M1.Y.X,  X.Y.X,  M1.Y.M1     (tensor_messages, k >= 1)
            tr(M2 M2 M2),  |M2.M1|^2                                     (cubic)

        **Representation.** A symmetric traceless tensor is its 5 components in the orthonormal basis ``E_m``
        (``sym_basis``): ``sqrt2 xy, sqrt2 yz, (2 zz - xx - yy)/sqrt6, sqrt2 xz, (xx - yy)/sqrt2``. Then ``A:B`` is
        the dot product of the components, ``sym0(x y^T)_m = x.E_m.y`` and ``(A.x) = sum_m A_m E_m.x``; ``ub`` is
        ``E_m.u`` ``(B, n, n, 5, 3)`` and ``uu = ub.u``. No per-pair rank-2 array is formed: every term is a
        per-pair scalar or vector times ``u``, ``uu``, ``ub`` or a neighbour moment, summed over ``j`` in the
        expression that forms it. The radial functions of all terms come from one matrix product (:meth:`_radial`).
        """
        C = self.C
        s = s[:, None] if s.dim() == 3 else s
        passing = self.tensor_messages and k > 0
        E = self.sym_basis
        ue, uue = u[:, :, :, None, :], uu[:, :, :, None, :]  # (B, i, j, 1, .)
        g = self._radial(basis, torch.cat([self.radial[k], self.radial_t[k - 1]]) if passing else self.radial[k])
        w0, w1, w2 = g[0] * s, g[1] * s, g[2] * s  # scalar weights of 1, u, u u - 1/3
        if passing:
            a = PASS * self.gate[k - 1](h)
            V = torch.einsum("dc,bnca->bnda", self.pass_mix[k - 1, 0], v1) * a[..., :C, None]  # (B, j, C, 3)
            T = torch.einsum("dc,bncm->bndm", self.pass_mix[k - 1, 1], v2) * a[..., C:, None]  # (B, j, C, 5)
            p1 = torch.einsum("bjca,bija->bijc", V, u)
            p2 = torch.einsum("bjcm,bijm->bijc", T, uu)
            q = torch.einsum("bjcm,bijmd->bijcd", T, ub)  # T_j.u (B, i, j, C, 3)
            w0, w1, w2 = w0 + (g[3] * p1 + g[4] * p2), w1 + (g[5] * p1 + g[6] * p2), w2 + (g[7] * p1 + g[8] * p2)
            z = g[11][..., None] * V[:, None] + g[12][..., None] * q  # (B, i, j, C, 3): its product with u goes to M2
            m1 = torch.einsum("bijc,bija->bica", w1, u) + torch.einsum("bijc,bjca->bica", g[9], V) + torch.einsum("bijc,bijca->bica", g[10], q)
            m2 = torch.einsum("bijc,bijm->bicm", w2, uu) + torch.einsum("bijc,bjcm->bicm", g[13], T) + torch.einsum("bijmd,bijcd->bicm", ub, z)
        else:
            m1 = torch.einsum("bijc,bija->bica", w1, u)
            m2 = torch.einsum("bijc,bijm->bicm", w2, uu)
        m0 = w0.sum(2)
        m1b = torch.einsum("mad,bnca->bncmd", E, m1)  # E_m.M1 (B, n, C, 5, 3)
        s11 = (m1b * m1[..., None, :]).sum(-1)  # sym0 of M1 M1^T
        g1 = torch.einsum("bnca,bnka->bnck", m1, m1).flatten(-2)
        g2 = torch.einsum("bncm,bnkm->bnck", m2, m2).flatten(-2)
        g3 = torch.einsum("bncm,bnkm->bnck", s11, m2).flatten(-2)
        inv, scale = [m0, g1, g2, g3], self.inv_scale[k]
        if self.cubic:
            mv = (m2[..., None] * m1b).sum(-2)  # M2.M1
            full = torch.einsum("mad,bncm->bncad", E, m2)
            inv += [torch.einsum("bncad,bncde,bncea->bnc", full, full, full), mv.square().sum(-1)]
        if passing:
            X = torch.einsum("dc,bnca->bnda", self.cross_mix[k - 1, 0], v1)
            Y = torch.einsum("dc,bncm->bndm", self.cross_mix[k - 1, 1], v2)
            s1x = (m1b * X[..., None, :]).sum(-1)
            sxx = (torch.einsum("mad,bnca->bncmd", E, X) * X[..., None, :]).sum(-1)
            # X.M1, Y:M2, then per channel M1.M2.X, X.M2.X, M1.Y.X, X.Y.X, and M1.Y.M1
            quad = torch.stack([(m2 * s1x).sum(-1), (m2 * sxx).sum(-1), (Y * s1x).sum(-1), (Y * sxx).sum(-1)], dim=-1)
            inv += [(X * m1).sum(-1), (Y * m2).sum(-1), quad.flatten(-2), (Y * s11).sum(-1)]
        if len(inv) > 4:
            scale = torch.cat([scale, self.inv_scale_x[k]])[: sum(x.shape[-1] for x in inv)]  # round 0 has no cross invariants
        inv = torch.cat(inv, dim=-1) * torch.exp(scale)
        return torch.asinh(inv), m1, m2

    def _excess(self, drive, zv, member, empty):
        """``N_i - Z_i`` ``(B, n)`` of the populations ``N_i = Z_frag Z_i e^{u_i} / sum_j Z_j e^{u_j}``, ``u = 4 tanh(-drive/4)``.

        With ``m = sum_j Z_j expm1(u_j) / Z_frag`` the excess is ``Z_i (expm1(u_i) - m)/(1 + m)``:
        the same populations, but the charge is not the difference of two numbers of order ``Z``.
        """
        e = torch.expm1(4.0 * torch.tanh(-0.25 * drive))
        m = (((zv * e) @ member) / (zv @ member + empty)) @ member.T  # (B, n): fragment mean of expm1(u)
        return zv * (e - m) / (1.0 + m)

    # ------------------------------------------------------------------ energy

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` (network part), ``atoms.charge`` [e], ``atoms.dipole`` [e Å], ``graphs.energy`` ``(B,)`` [eV].

        Reads ``atoms.pos`` [Å], ``atoms.Z`` (every graph the same species
        sequence: the benchmark's static batches) and, if present,
        ``atoms.frag``; without it the graph is one fragment. With ``electrostatics`` the energy
        excludes the reference on-site energy ``onsite_ref[Z].sum()`` of the composition (module docstring).
        """
        B = frame["graphs"].batch_size[0]
        pos = frame["atoms", "pos"]
        n = pos.shape[0] // B
        x = pos.reshape(B, n, 3)
        z = frame["atoms", "Z"][:n]
        eye = torch.eye(n, dtype=x.dtype, device=x.device)
        mask = 1.0 - eye
        y = x[:, None, :, :] - x[:, :, None, :]
        r = (y.square().sum(-1) + eye).sqrt()
        u = y / r[..., None]
        t = (r / self.r_cut).clamp(max=1.0)
        cut = (1.0 - t * t) ** 3 * mask  # C2 at r_cut
        basis = torch.exp(-0.5 * ((r[..., None] - self.center) / self.gauss) ** 2) * cut[..., None]

        if self.extended:
            ub = torch.einsum("mad,bija->bijmd", self.sym_basis, u)  # E_m.u (B, n, n, 5, 3)
            uu = (ub * u[..., None, :]).sum(-1)  # traceless u u, 5 components (see _round)
            inv, v1, v2 = self._round(0, basis, u, uu, ub, self.source(z)[None].expand(B, -1, -1), None, None, None)
            h = self.feat1(torch.cat([self.embed(z)[None].expand(B, -1, -1), inv], dim=-1))
            for k in range(1, self.rounds):
                s2 = (self.mix if k == 1 else self.mix_more[k - 2])(h)
                if self.messages:
                    proj = self.proj if k == 1 else self.proj_more[k - 2]
                    p1 = torch.einsum("bjca,bija->bijc", v1, u)
                    p2 = torch.einsum("bjcm,bijm->bijc", v2, uu)
                    s2 = s2[:, None] + proj[0] * torch.asinh(p1) + proj[1] * torch.asinh(p2)
                inv, v1, v2 = self._round(k, basis, u, uu, ub, s2, h, v1, v2)
                h = (self.feat2 if k == 1 else self.feat_more[k - 2])(torch.cat([h, inv], dim=-1))
            m1 = v1
        else:
            uu = u[..., :, None] * u[..., None, :] - torch.eye(3, dtype=x.dtype, device=x.device) / 3.0
            inv, v1, v2 = self._invariants(0, basis, u, uu, self.source(z)[None].expand(B, -1, -1))
            h = self.feat1(torch.cat([self.embed(z)[None].expand(B, -1, -1), inv], dim=-1))
            s2 = self.mix(h)
            if self.messages:
                # Neighbour j shows atom i the projections of its own round-1 moments on the pair direction: invariant
                # pair scalars (B, i, j, C) that carry the orientation of j's environment relative to the pair.
                p1 = torch.einsum("bjca,bija->bijc", v1, u)
                p2 = torch.einsum("bjcad,bija,bijd->bijc", v2, u, u)
                s2 = s2[:, None] + self.proj[0] * torch.asinh(p1) + self.proj[1] * torch.asinh(p2)
            inv, m1, _ = self._invariants(1, basis, u, uu, s2)
            h = self.feat2(torch.cat([h, inv], dim=-1))
        atom = self.scale * self.atom(h)[..., 0] + self.offset[z]
        total = atom.sum(-1)

        if self.electrostatics or self.exchange:
            K = self.K
            d = self.density(h)
            zv = self.valence[z]
            # exponents and cloud fractions as prior + difference (differences via expm1 / log1p)
            b0 = self.ref_width[z]
            db = b0 * torch.expm1(self.width_shift[z] + LN2 * torch.tanh(d[..., 2 + K : 2 + 2 * K]))
            b = b0 + db
            f0 = self.ref_split[z]
            logit = self.split_shift[z] + d[..., 2 : 2 + K]
            logit = logit - logit.max(-1, keepdim=True).values.detach()  # softmax is shift-invariant; keeps expm1 finite
            dfrac = f0 * torch.expm1(logit - torch.log1p((f0 * torch.expm1(logit)).sum(-1, keepdim=True)))
            frac = f0 + dfrac  # = softmax(log f0 + logit)
            keys = frame.keys(include_nested=True)
            frag = frame["atoms", "frag"][:n] if ("atoms", "frag") in keys else torch.zeros_like(z)
            member = nn.functional.one_hot(frag, self.max_fragments).to(x.dtype)
            empty = (member.sum(0) == 0).to(x.dtype)
            moments = self.electrostatics and (self.dipoles or self.induction)
            c = (self.ref_width[z, 0] * torch.exp(LN2 * torch.tanh(self.dipole_shift[z])))[None] if moments else None
            field = SlaterField(y / BOHR, zv, b, c, self.kernels)
            chi = d[..., 0]
            excess = self._excess(chi, zv, member, empty)
            if self.electrostatics:
                soft = nn.functional.softplus(self.raw_soft + d[..., 1])
                for _ in range(self.response):
                    g = (frac * field.potential((zv + excess)[..., None] * frac, -excess, cut)).sum(-1)
                    excess = self._excess(chi + soft * g, zv, member, empty)
            cloud0 = zv[:, None] * f0  # (n, K): the reference atom
            dcloud = excess[..., None] * frac + zv[:, None] * dfrac
            cloud = cloud0 + dcloud  # (B, n, K)
            mu = None
            if self.dipoles:
                raw = torch.einsum("bnc,bnca->bna", d[..., 2 + 2 * K :], m1)
                # mu = mu_max tanh(|raw|/mu_max) raw/|raw|; tanh(s)/s as a function of q = s^2, series below q = 1e-4
                q = raw.square().sum(-1, keepdim=True) / self.mu_max**2
                tiny = q < 1e-4
                root = torch.where(tiny, torch.ones_like(q), q).sqrt()
                mu = raw * torch.where(tiny, 1.0 + q * (-1.0 / 3.0 + q * (2.0 / 15.0 - q * (17.0 / 315.0))), torch.tanh(root) / root)
            au = torch.zeros_like(total)
            other = (1.0 - member @ member.T) * mask  # pairs in different fragments
            if not self.elst_all:
                field.restrict(other, moments)
            if self.electrostatics:
                au = au + field.pair_energy(cloud, -excess) + field.onsite_difference(cloud0, dcloud, b0, db)
                if self.flat_onsite:
                    au = au - (self.onsite_dn[z] * dcloud).sum((1, 2)) - (self.onsite_db[z] * db).sum((1, 2))
                if mu is not None:
                    au = au + field.dipole_energy(cloud, mu)
                if self.induction:
                    alpha = nn.functional.softplus(self.raw_pol)[z]
                    au = au - 0.5 * (alpha * field.field(cloud, mu, other).square().sum(-1)).sum(-1)
            if self.exchange:
                kk = nn.functional.softplus(self.raw_K)[z[:, None], z[None, :]]
                kk = 0.5 * (kk + kk.T) * (mask if self.exch_all else other)
                a = nn.functional.softplus(self.raw_alpha)
                s = torch.relu(field.overlap(cloud))
                au = au + 0.5 * (kk * ((s + EPS_OVERLAP) ** a - EPS_OVERLAP**a)).sum((1, 2))
            total = total + HARTREE * au
            frame["atoms", "charge"] = (-excess).reshape(-1)
            if mu is not None:
                frame["atoms", "dipole"] = (BOHR * mu).reshape(-1, 3)  # e Å
        frame["atoms", "energy"] = atom.reshape(-1)
        frame["graphs", "energy"] = total
        return frame
