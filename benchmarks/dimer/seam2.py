"""Seam2: the invariant network of ``seam.py`` with multipolar Slater atoms and no fragment labels.

**Untrained prototype.** Nothing in this file has been fitted or scored; every number is a starting
value. Identities are checked by ``theory/seam2_checks.py`` (CPU, float64, random parameters).

The network, the kernels ``V``, ``T``, ``O`` and their ladders (:class:`seam.SlaterKernels`), and the float32 forms
(reference-subtracted on-site energy, screening functions ``v``, ``tau``) are those of ``seam.py`` and
are imported from it. What changes is the physics (atomic units between the network and the final sum;
positions in Å and energies in eV at the interface)::

    E = sum_i e_i + [E_elst - sum_i E_ref(z_i) - sum_i g0(z_i) dN_i] + E_exch + E_hop  (+ E_ind) (+ E_disp)

``E_ind`` and ``E_disp`` (sections 5 and 6) are off by default and then absent from the graph and from the parameters.

**1. Density of an atom.** A point core ``Z_i``, ``K`` spherical Slater clouds
``N_ik g_{b_ik}``, ``g_b(r) = b^3/(8 pi) e^{-br}``, and one multipolar cloud of exponent ``c_i`` with
charge density (``mu``: dipole, ``Q``: traceless second moment ``int rho r r``; Stone's quadrupole is ``3Q/2``)::

    rho_i^mult(r) = [ -mu_i . grad + 1/2 Q_i : grad grad ] g_{c_i}(|r - x_i|)

    mu_i = bound(sum_c d_ic M1_ic; mu_max),   Q_i = bound(sum_c e_ic M2_ic; q_max),
    bound(A; m) = m tanh(|A|/m) A/|A|                      (Euclidean / Frobenius norm)

``M1``, ``M2`` are the round-2 vector and traceless-tensor moments of the network, so ``mu`` and ``Q`` are
equivariant without a local frame; ``tanh(s)/s`` is evaluated as a function of ``s^2`` (series below 1e-4).
``mu_max = 1 e Å``, ``q_max = 1 e Å^2``. ``c_i`` is one learnable exponent per species as in ``seam.py``
(``tie_multipole``: ``c_i = b_i0``, the one-exponent atom of ``theory/swarm/aniso/report.md`` when ``clouds = 1``).

**2. Electrostatics**: the Coulomb energy of these densities over all pairs, no cutoff, no exclusions.
Charge terms exactly as in ``seam.py`` (lines 1-4 of its ``E_elst``). With ``y = x_j - x_i``, ``u = y/R``,
``f_n = ((1/R) d/dR)^n F`` and, for a site with operator ``[n - m.grad + 1/2 Q:grad grad]``, the bilinear form
of ``theory/swarm/aniso/report.md`` section 2.3 (``Q`` traceless)::

    multipole i - charges j:   sum_{i!=j} [ -(mu_i.u) Phi' + 1/2 (u.Q_i.u) (Phi'' - Phi'/R) ],
                               Phi(R) = Z_j V(R; c_i) - sum_l N_jl T(R; c_i, b_jl)
    multipole i - multipole j: 1/2 sum_{i!=j} <i|T|j>,   F = T(R; c_i, c_j),
        <i|F|j> = -[ (mu_i.mu_j) f1 + (mu_i.u)(mu_j.u) R^2 f2 ]
                  - 1/2 [ (mu_i.u)(u.Q_j.u) R^3 f3 + 2 (mu_i.Q_j.u) R f2 ]
                  + 1/2 [ (mu_j.u)(u.Q_i.u) R^3 f3 + 2 (mu_j.Q_i.u) R f2 ]
                  + 1/4 [ (u.Q_i.u)(u.Q_j.u) R^4 f4 + 4 (u.Q_i.Q_j.u) R^2 f3 + 2 (Q_i:Q_j) f2 ]
    on-site:                   sum_i [ c_i^3 |mu_i|^2 / 96 + c_i^5 (Q_i:Q_i) / 960 ]

The on-site line is the ``R -> 0`` limit of half the pair form: ``-f1(0)/2 = c^3/96`` and ``f2(0)/4 = c^5/960``
(``T = t0 + t2 R^2 + t4 R^4 + ...``, ``f2(0) = 8 t4 = c^5/240``); in Fourier space the quadrupole self-energy is
``(Q:Q/30 pi) int k^4 ghat(k)^2 dk``. Dipole-quadrupole and multipole-own-charge terms vanish on one site
(parity; tracelessness). Far field: ``V, T -> 1/R``, so the energy is that of point charges ``q_i = Z_i - N_i``,
point dipoles and point quadrupoles whatever the exponents are. ``E_ref`` is the reference on-site energy of
``seam.py``; ``g0 dN`` is explained in section 4.

Ladders (:class:`seam.SlaterKernels`). In the variables ``x = (a+b)R/2``, ``y = (a-b)R/2``, ``w = y^2`` of
``seam.py``, with the Euler operator ``D = R d/dR``::

    (1/R d/dR) [ e^{-x} G / (x^3 R^n) ] = e^{-x} [(D - x - 3 - n) G] / (x^3 R^{n+2}),   G = P0 + Pc C2(y) + Ps S2(y)
    (D - x - k) G:   P0 -> (D - x - k) P0 + Pc/6,   Pc -> (D - x - k - 4) Pc + Ps,   Ps -> (D - x - k - 5) Ps + w Pc

so every rung has the form of ``T`` and ``O`` themselves (two exponentials, no division by ``a - b``); the
polynomials are generated at construction by exact rational arithmetic. They are then written in ``x`` and
``q = ((a-b)/(a+b))^2`` and divided by the power of ``x`` of their prefactor (exact term by term once ``C2, S2`` are
expanded to ``C_k, S_k``, ``k = 4`` for the fourth-order Coulomb ladder), and the point-multipole part of a Coulomb
rung, ``[1 - e^{-x} sum_{m<n} x^m/m!]/x^n``, is the one-variable function ``E_n(x)``: there is no small-``R`` series
of the ladders and no branch on ``R``. ``T`` has its first odd power at ``R^7`` and ``O`` at ``R^5``, so ``f4`` (and
``f3`` of ``O``) diverge at ``R = 0`` while the combinations that enter, ``R^2 f3`` and ``R^4 f4``, are finite; those are
what the ladder returns. The kernels of two multipolar clouds are symmetric in the two atoms and are evaluated
on the pairs ``i < j`` (Coulomb and softened-overlap ladder in one pass, :meth:`seam.SlaterKernels.ladders`).

**3. Exchange (Pauli) repulsion**: linear in the overlap of the valence electron densities with every
exponent multiplied by one ``lambda`` (start 0.96), ``theory/swarm/aniso/report.md`` sections 5 and 7::

    E_exch = sum_{i<j} k(z_i, z_j) S_ij,      S_ij = <i|O_lambda|j>,   O_lambda = O(R; lambda a, lambda b)
    S_ij = sum_kl N_ik N_jl O_lambda(b_ik, b_jl)
         + sum_l N_jl [ (mu_i.u) R f1 - 1/2 (u.Q_i.u) R^2 f2 ](lambda c_i, lambda b_jl)  +  (i <-> j, u -> -u)
         + <i|O_lambda|j>(lambda c_i, lambda c_j)        (the multipole-multipole form above, F = O)

(the electron cloud has moments ``-mu``, ``-Q``, which flips the cloud-multipole sign only). ``k > 0`` per species
pair (softplus, start 8 Hartree), ``lambda = 0.5 + sigmoid(.)``. **Every pair ``i != j``, bonded or not**: there is no
fragment or bond definition, the term is strictly pair-additive (size-consistent), and inside a molecule it is
a bounded, smooth function of the local geometry that the atom energies ``e_i`` (same cutoff) can absorb. No
guard on the sign of ``S_ij``: the form is linear, so it is smooth where an atom-pair overlap changes sign, and
it is bounded below because ``mu``, ``Q`` are bounded and every kernel is finite at ``R = 0``. A guard on the
*total* overlap of two molecules would need a molecule definition.

**4. Charges without fragments** (``theory/swarm/nofrag/report.md``, the gated-hop functional). Every atom starts
neutral, ``N_i = Z_i``; all charge is carried by directed pair transfers ``p_ij >= 0`` (electrons from ``i`` to
``j``) on pairs inside the network cutoff::

    N_i  = Z_i + dN_i,     dN_i = sum_j (cap_j p_ji - cap_i p_ij)                (sum_i dN_i = 0 identically)
    t_ij = k_t cut(r_ij) [ (O_ij + eps)^gamma - eps^gamma ],   O_ij = sum_kl f_ik f_jl O(R; b_ik, b_jl)
    D0_ij = D_min + softplus(a_i) + softplus(d_j)                                 (>= D_min by construction)
    D_ij = D0_ij + v_j - v_i,      v_i = sum_k f_ik dE_loc/dN_ik - g0(z_i)
    Df   = D_min + w softplus((D - D_min)/w),  w = D_min/4                        (gap floor on the shifted gap)
    p_ij = 4 t^2 / (r (r + Df)),   r = sqrt(Df^2 + 4 t^2)                         (= 1 - Df/r)
    E_hop = sum_{i,j} cap_i [ D0_ij p_ij - 4 t_ij^2 / r_ij ]                      (= D0 p - 2 t sqrt(p (2 - p)))

``a_i``, ``d_j`` are network outputs plus a species parameter (donor and acceptor level; start: ``LEVEL_DONOR``,
``LEVEL_ACCEPTOR``), ``k_t`` and ``gamma`` global (start 7.8 Hartree, 0.71), ``D_min = 0.25`` Hartree, ``cut`` the C2 network cutoff, so ``t = 0`` and ``p = 0``
*exactly* beyond ``r_cut``. ``E_loc`` is the charge part of ``E_elst`` with its two-centre terms times ``cut`` (the
local response of ``seam.py``): ``v = v0 + J dN`` with ``J_ii = sum_kl f_ik f_il T(0; b_ik, b_il)`` and
``J_ij = cut (1/R - sum_kl f_ik f_jl tau_ijkl)``. ``g0(z)`` is the on-site potential of the neutral reference atom
of the species; it is subtracted in ``v`` and, consistently, ``g0 dN`` is subtracted from the energy: the
first-order on-site term of the Slater model (2.4 Hartree between H and O, an electronegativity it has no reason to
get right) is replaced by the learnable levels. ``cap_i = (1 + (P_i/(0.9 Z_i))^4)^(-1/4)`` with
``P_i = sum_j p_max,ij`` and ``p_max = p(D_min, t)`` depends on the geometry only and keeps ``N_i > 0.1 Z_i``.

Solver: ``transfer_steps`` Newton steps on ``s = dN(p(D(s)))`` from ``s = 0``, unrolled in the graph
(``(1 + L J) ds = -(s - dN)``, ``L`` the graph Laplacian of the weights ``cap_i c_ij + cap_j c_ji``,
``c = -dp/dD``; one dense ``n x n`` solve per step). The energy is the explicit function above of the ``p`` of the
last evaluation, so forces are exact derivatives at any step count (default 3); ``graphs.transfer_residual`` is
``max_i |s_i - dN_i(p(D(s)))|`` [e]. ``transfer_steps = 0``: the closed form at ``v = v0``, no ``J``, no solve.
``transfer = False``: none of this is built, every atom is neutral.

Integer charges at separation. Guaranteed by construction, not by the network: (i) the base population is
``Z_i`` exactly, (ii) ``p_ij = 0`` exactly for ``r_ij >= r_cut`` because ``t = 0`` and ``Df >= D_min > 0`` whatever the
network outputs are, (iii) the pair sum conserves charge. Inside the cutoff ``p_ij <= 2 t^2/D_min^2``.

Deviations from the two theory reports:

- aniso: ``K`` spherical clouds and a separate multipole exponent instead of one exponent per atom
  (``clouds = 1, tie_multipole = True`` is the report's atom); ``Q`` is traceless by construction; the exchange acts
  on bonded pairs too, where the report calibrated nothing; the electron count of the exchange density is the
  electrostatic one (the report's tail-fitted cloud held 1.45 x the valence electrons).
- nofrag: the gap floor acts on the shifted gap ``D`` through a softplus, so where it is active the map is not the
  stationarity condition of ``E_hop + E_C`` (the report floors the bare gap only); ``J`` and ``v`` carry the cutoff
  and only the charge part of ``E_elst``, while the energy uses the full ``E_elst``; ``g0`` is subtracted; the donor
  capacity ``cap`` is new; the hopping uses fraction-weighted two-cloud overlaps and ``eps``; Newton without line
  search and with a fixed step count; the gap is the additive ``donor_i + acceptor_j``, not ``softplus(I_i - A_j)``;
  transfers run on bonded pairs with constants the report fitted between molecules.
- nofrag section 2.4 (induced Slater dipoles, section 5 here): the cloud self-energy is explicit and the network
  predicts the intrinsic stiffness; the field of an atom's own permanent dipole is dropped; the report fitted the
  induced dipoles together with a charge flow that responds to the field, while here the transferred charges see
  neither the field of distant molecules nor ``graphs.field``, so the induced dipoles carry the whole long-range
  response; ``alpha0`` is a scalar, so the anisotropy of the molecular polarizability comes from the coupling ``T``
  alone, and with the diffuse clouds that is a few per cent (RHF/6-31G*: 0.3 to 0.9 of the mean for the two molecules
  of the benchmark; ``theory/seam2_checks.py``, induction block (c)).

**5. Induction** (``induction``; off by default). Every atom carries an induced dipole ``p_i`` on its own Slater
cloud, charge density ``-p_i . grad g_{a_i}``, and the energy is the minimum over ``p`` of::

    W[p] = sum_i |p_i|^2 / (2 alpha0_i)  +  sum_i a_i^3 |p_i|^2 / 96  -  sum_i p_i . F_i  +  1/2 sum_{i!=j} p_i . T_ij . p_j

    a_i      = 0.42 b0_0(z_i) 2^tanh(s(z_i) + net_i)          exponent of the induced cloud [1/bohr], within 2x of its prior
    alpha0_i = softplus(r(z_i) + net_i)                        intrinsic polarizability [bohr^3] (everything that resists
                                                               the dipole except its own Coulomb energy)
    alpha_i  = 1 / (1/alpha0_i + a_i^3/48)  <  48/a_i^3        polarizability of the isolated atom: what the functional
                                                               gives for one site in a uniform field
    T_ij . p = -[ f1 p + R^2 f2 (u.p) u ](R_ij; a_i, a_j)       Slater dipole-dipole tensor (-> (1 - 3 u u)/R^3 . p)
    F_i = sum_{j!=i} { [Z_j V'(R; a_i)/R - sum_l N_jl T'(R; a_i, b_jl)/R] y_ij
                      + f1 mu_j + R^2 f2 (mu_j.u) u + 1/2 (u.Q_j.u) R^3 f3 u + R f2 Q_j.u }(R_ij; a_i, c_j)

``-p_i . F_i`` is the Coulomb energy of the induced cloud of ``i`` with core, clouds (transferred charge included),
dipole and quadrupole of ``j``: the forms of section 2 with ``mu_i -> p_i``, ``c_i -> a_i``. The second term of ``W``
is the Coulomb self-energy of the induced cloud (the ``R -> 0`` limit of half the pair term, as for ``mu``), kept
separate from ``1/alpha0``; it is what caps the on-site polarizability at ``48/a^3`` (``theory/swarm/nofrag/report.md``
section 2.4). The parametrisation respects the cap by construction: the network predicts ``alpha0 > 0`` and the
exponent, never ``alpha`` itself, so ``alpha < min(alpha0, 48/a^3)`` whatever the outputs are. Priors: ``a = 0.42 b``
(the alkane fit of that report; cap 91, 25, 36 bohr^3 for C, H, O) and ``alpha`` = 8.6959, 2.7927, 5.7494 bohr^3
for C, H, O (atom-in-molecule values fitted to molecular polarizabilities with an interacting-dipole model:
P. T. van Duijnen and M. Swart, J. Phys. Chem. A 102, 2399 (1998)); ``r(z)`` starts where ``alpha`` equals them.

Positive definiteness (no Thole parameter). The Hessian is ``A = diag(1/alpha0) + C`` with
``C = diag(a^3/48) + T``. ``p . C . p / 2`` is the Coulomb energy of the charge density
``sum_i -p_i . grad g_{a_i}(r - x_i)``, in Fourier space ``(1/4 pi^2) int |rho(k)|^2 / k^2 d^3k >= 0``, for every geometry
and every set of exponents, coincident atoms included. Hence ``A >= diag(1/alpha0) > 0``: the minimiser is unique,
``|p|_2 <= max(alpha0) |F|_2``, ``0 >= E_ind >= -1/2 sum_i alpha0_i |F_i|^2``, and ``F`` is bounded because every kernel
is finite at ``R = 0``. There is no polarisation catastrophe at any distance and nothing to tune.

All pairs, no exclusion, no fragment. ``F_i`` contains the permanent density of the bonded neighbours, and ``T`` couples
bonded atoms. Inside a molecule this is partly double counting in the usual sense (a fitted permanent multipole
already contains the polarisation by the rest of the molecule), and force fields remove it with exclusion lists or
polarisation groups, which need a bond or fragment definition. Here it is kept, for three reasons: (i) the
permanent ``mu``, ``Q`` and the charges are network outputs trained jointly with ``alpha0`` and ``a``, so they are
whatever makes ``permanent + induced`` right, there is nothing fitted beforehand to count twice; (ii) the term is
bounded as above and smooth, and its short-range part is a function of the local geometry that the atom energies
can absorb; (iii) an exclusion would make the energy discontinuous in the definition of a bond. One on-site
term is dropped: the field of an atom's own ``mu_i`` on its own induced cloud (``j = i`` in ``F_i``;
``-a^3 c^3/(6 (a+c)^3) mu_i``), which would only rescale the network's dipole.

Solver: ``p_0 = alpha F`` (the non-iterated answer) and ``induction_steps`` conjugate-gradient steps preconditioned
with ``alpha`` (the exact inverse of the diagonal of ``A``), unrolled in the graph; one step is one product
``T . d`` over the pairs, no ``3n x 3n`` matrix is formed or solved. The energy is ``W[p]`` of the last iterate,
written with the true residual ``r = F - A p`` (one more product) as ``E_ind = -1/2 sum_i p_i . (F_i + r_i)``: an
explicit function of the positions at any step count, so the forces are its exact derivatives, converged or not.
It is variational, ``W[p] - min W = 1/2 r . A^-1 . r``, between 0 and ``1/2 sum_i alpha0_i |r_i|^2``; that bound is
``graphs.induction_bound`` [eV] and ``graphs.induction_residual`` is ``max_i alpha_i |r_i|`` [e Å]. The denominators of the
iteration carry ``+ 1e-30`` so an exactly converged system gives zero steps instead of 0/0.

Range. The kernels act on every pair, like the electrostatics; nothing is multiplied by the network cutoff.
At long range ``T -> (1 - 3 u u)/R^3`` and ``F`` is the field of point charges, dipoles and quadrupoles, so two
molecules have ``E_ind -> -1/2 F . alpha_mol . F`` with ``alpha_mol = sum_ij (A^-1)_ij`` of each molecule.

``external_field`` (off by default): a uniform field ``graphs.field`` [V/Å] is added to ``F_i`` and
``-field . (sum_i q_i x_i + mu_i)`` to the energy, so ``-dE/dfield`` is the dipole of the model and its second
derivative the polarizability ``sum_ij (A^-1)_ij``. The transferred charges do not respond to it.

**6. Dispersion** (``dispersion``; off by default)::

    E_disp = - sum_{i<j} C6_ij D_ij,      D_ij = 1/6 tr[T_ij . T_ij] = [ 2 f1^2 + (f1 + R^2 f2)^2 ] / 6   at (R_ij; a_i, a_j)
    C6_ij  = 3/2 alpha_i alpha_j / ( sqrt(alpha_i/n_i) + sqrt(alpha_j/n_j) ),     n_i = softplus(e(z_i) + net_i)

Derivation. Two isotropic oscillators (polarizabilities ``alpha``, frequencies ``w``) whose dipoles are coupled by a
tensor ``T`` have the second-order zero-point energy ``-(1/4) alpha_i alpha_j w_i w_j/(w_i + w_j) tr[T.T]``. With the point
tensor, ``tr[T.T] = 6/R^6`` and this is London's ``-C6/R^6``, ``C6 = 3/2 alpha_i alpha_j w_i w_j/(w_i + w_j)``. Here the
fluctuating dipoles sit on the same Slater clouds ``a_i`` as the induced ones, so ``T`` is the tensor of section 5
and ``1/R^6`` becomes ``D_ij``: in the notation ``-f6 C6/R^6``, ``f6 = R^6 D_ij``. No damping parameter: ``D -> 1/R^6`` up
to ``e^{-aR}``, ``D(0) = f1(0)^2/2 = a_i^6 a_j^6/(72 (a_i+a_j)^6)`` is finite, ``D >= 0`` and it is even in ``R`` to fifth
order (first odd power ``R^5``: no cusp). The combination rule is Slater-Kirkwood (``w = sqrt(n/alpha)`` in London's formula), with the
polarizability ``alpha_i`` of section 5, so induction and dispersion share it and the only new quantity is the
effective electron number ``n_i > 0`` (priors 0.80, 2.49, 3.15 for H, C, O: T. A. Halgren, J. Am. Chem. Soc.
114, 7827 (1992)). What is standard and what is not: the Tang-Toennies function, the incomplete gamma function
``1 - e^{-x} sum_{k<=6} x^k/k!`` with ``x = bR`` and ``b`` the Born-Mayer exponent of the repulsion (or, in Slater-ISA
force fields, ``x`` from the logarithmic derivative of the density overlap), is the standard one and is an
interpolation with one fitted exponent; taking the trace of the squared damped dipole tensor instead is the HIPPO
construction (J. A. Rackers et al., J. Chem. Theory Comput. 17, 7056 (2021)); the choices here are the
two-exponent Slater-cloud tensor of this file, the exponents of the induced clouds, and Slater-Kirkwood on the
induction polarizability instead of a product of per-atom coefficients. Pairwise, isotropic, all pairs
``i != j`` including bonded ones (bounded: at most ``C6_ij D_ij(0)``); no three-body term, and ``alpha_i`` is the on-site
value, not the molecular response of section 5. No ``C8``: it would be a second trace (the dipole-quadrupole
tensor, rungs ``f2``, ``f3`` of the same ladder) times a ratio ``C8/C6`` per species that nothing in this benchmark can
determine (the labels are Hartree-Fock, which has no dispersion at all, so even ``C6`` is a prior here).

Not in this file: net-charged systems (the base population is ``Z_i``).

Compile: ``energy`` plus forces traces as one dynamo graph with zero breaks when the positions enter as a
live leaf (``Derivative.mark_leaves``), with or without sections 5 and 6.

Sources: as in ``seam.py`` (Coulson 1942; Roothaan 1951; Rackers et al. 2017; Van Vleet et al. 2016);
multipole operators on a Slater overlap kernel: J. A. Rackers and J. W. Ponder, J. Chem. Phys. 150, 084104
(2019); the two-level pair term: S. M. Valone and S. R. Atlas, J. Chem. Phys. 120, 7262 (2004); interacting
induced dipoles: J. Applequist et al., J. Am. Chem. Soc. 94, 2952 (1972), B. T. Thole, Chem. Phys. 59, 341
(1981); F. London, Z. Phys. Chem. B 11, 222 (1930); J. C. Slater and J. G. Kirkwood, Phys. Rev. 37, 682 (1931);
K. T. Tang and J. P. Toennies, J. Chem. Phys. 80, 3726 (1984). Citations from memory; every formula is checked
against quadrature or an independent construction in ``theory/seam2_checks.py``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential
from seam import (
    BOHR,
    EPS_OVERLAP,
    HARTREE,
    LN2,
    NUM_SPECIES,
    VALENCE,
    WIDTH_ELEMENT,
    WIDTH_ROLE,
    SlaterField,
    SlaterKernels,
    slater_onsite,
)

#: starting donor and acceptor parts of the gap per species code [Hartree]: D0 = D_min + donor_i + acceptor_j. An additive
#: approximation of the element levels fitted in theory/swarm/nofrag (t3_m1ec_f25.json: H gives little, C and O accept
#: from C and O at the floor); unused codes 0.25.
LEVEL_DONOR = (0.25, 1.6, 1.6, 1.6, 0.25, 0.05, 0.05, 0.25, 0.05, 0.05)
LEVEL_ACCEPTOR = (0.25, 1.3, 1.3, 1.3, 0.25, 0.05, 0.05, 0.25, 0.4, 0.4)
#: the ladder kernels are those of ``seam.py`` (the name the checks import)
SlaterLadder = SlaterKernels
#: exponent of the induced-dipole cloud over the prior exponent of the first valence cloud (theory/swarm/nofrag, alkanes)
INDUCED_WIDTH = 0.42
#: starting polarizability of the isolated atom per species code [bohr^3]: H, C, O of van Duijnen and Swart (1998); unused codes 1
POLARIZABILITY_ATOM = (1.0, 2.7927, 2.7927, 2.7927, 1.0, 8.6959, 8.6959, 1.0, 5.7494, 5.7494)
#: starting Slater-Kirkwood effective electron number per species code: H, C, O of Halgren (1992); unused codes 1
ELECTRONS_EFFECTIVE = (1.0, 0.80, 0.80, 0.80, 1.0, 2.49, 2.49, 1.0, 3.15, 3.15)
#: added to the denominators of the conjugate-gradient steps (atomic units; representable in float32)
CG_FLOOR = 1e-30


class MultipoleField(SlaterField):
    """:class:`seam.SlaterField` (cores and spherical clouds) plus one multipolar Slater cloud per atom.

    Args:
        y, zv, b: As :class:`seam.SlaterField`.
        c: Exponents of the multipolar clouds [1/bohr] ``(B, n)`` or ``(1, n)``.
        ladder: The ladder kernels.
        rank: Highest multipole rank carried (1: dipoles, 2: dipoles and quadrupoles).
        coulomb: Build the kernels of :meth:`multipole_energy`.
        soften: ``lambda`` of the exchange overlap (scalar tensor); ``None``: no kernels of :meth:`overlap_matrix`.

    Moments are those of the charge density: ``mu`` ``(B, n, 3)`` [e bohr], ``theta`` ``(B, n, 3, 3)`` traceless
    symmetric [e bohr^2] or ``None`` with ``rank = 1``.
    """

    def __init__(
        self,
        y: torch.Tensor,
        zv: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor | None,
        ladder: SlaterLadder,
        *,
        rank: int,
        coulomb: bool,
        soften: torch.Tensor | None,
    ) -> None:
        super().__init__(y, zv, b, None, ladder)
        self.c, self.rank = c, rank
        self._moments = None
        R, m2 = self.R, self.mask
        R3 = R[..., None]
        m3 = m2[..., None]
        iu, ju, Rp = self.iu, self.ju, self.Rp  # the pairs i < j (kernels symmetric in the two atoms)
        order = 4 if rank == 2 else 2
        ladders = None
        if c is not None and coulomb and soften is not None:  # both ladders of the pair of multipolar clouds in one pass
            ladders = ladder.ladders(c[:, iu], c[:, ju], Rp, soften, order)
        if c is not None and coulomb:
            ci = c[:, :, None]  # exponent of the multipolar cloud of atom i of the pair (i, j)
            v1, v2 = ladder.potential(ci, R)
            self.dV, self.qV = v1 * m2, v2 * m2  # V'/R and V'' - V'/R at (R_ij; c_i): cloud i, core j
            t1, t2 = ladder.derivatives(ci[..., None], b[:, None, :, :], R3)
            self.dT, self.qT = t1 * m3, (t2 - t1) * m3  # T'/R and T'' - T'/R at (c_i, b_jl)
            f = torch.stack(ladder.coulomb(c[:, iu], c[:, ju], Rp, order) if ladders is None else ladders[0], dim=-1)
            self.TT = self.dense(f, f).unbind(-1)  # f1, f2, R^2 f3, R^4 f4 at (c_i, c_j)
        if soften is not None:
            sb = soften * b
            O = ladder.density_overlap(ladder.terms(sb[:, iu, :, None], sb[:, ju, None, :], Rp[..., None, None]))
            self.OS = self.dense(O, O.transpose(-1, -2))  # (B, i, j, k, l): softened overlap of the spherical clouds
            if c is not None:
                sc = soften * c
                o1, o2 = ladder.overlap_derivatives(sc[:, :, None, None], sb[:, None, :, :], R3)
                self.O1, self.O2 = o1 * m3 * R3, o2 * m3 * R3 * R3  # O' and O'' - O'/R at (c_i, b_jl)
                o = torch.stack(ladder.overlap(sc[:, iu], sc[:, ju], Rp, order)[1:] if ladders is None else ladders[1], dim=-1)
                self.OO = self.dense(o, o).unbind(-1)

    def _projections(self, mu: torch.Tensor, theta: torch.Tensor | None):
        """Contractions of the moments with ``u_ij`` shared by the pair forms (kept for the next call with the same moments).

        ``u_ji = -u_ij`` exactly, so the contractions with the moments of ``j`` are transposes of those of ``i``.
        """
        if self._moments is not None and self._moments[0] is mu and self._moments[1] is theta:
            return self._moments[2]
        u = self.u
        ai = torch.einsum("bia,bija->bij", mu, u)  # mu_i . u_ij
        bj = -ai.transpose(1, 2)  # mu_j . u_ij
        mm = torch.einsum("bia,bja->bij", mu, mu)
        quad = None
        if theta is not None:
            ti = torch.einsum("biac,bijc->bija", theta, u)  # Q_i . u_ij
            tj = -ti.transpose(1, 2)  # Q_j . u_ij
            qi = (ti * u).sum(-1)
            quad = (qi, qi.transpose(1, 2), torch.einsum("bia,bija->bij", mu, tj), torch.einsum("biac,bjac->bij", theta, theta), (ti * tj).sum(-1))
        self._moments = (mu, theta, (ai, bj, mm, quad))
        return self._moments[2]

    def _pair_form(self, f: tuple[torch.Tensor, ...], proj) -> torch.Tensor:
        """``<i|F|j>`` of two multipolar clouds ``(B, n, n)``, symmetric, from the ladder ``f1, f2[, R^2 f3, R^4 f4]`` of ``F``."""
        ai, bj, mm, quad = proj
        R = self.R
        out = -(f[0] * mm + f[1] * R * R * ai * bj)
        if quad is not None:
            qi, qj, mq, qq, uqqu = quad
            pd = -0.5 * (ai * qj * R * f[2] + 2.0 * mq * R * f[1])
            out = out + pd + pd.transpose(1, 2) + 0.25 * (qi * qj * f[3] + 4.0 * uqqu * f[2] + 2.0 * qq * f[1])
        return out

    def multipole_energy(self, pop: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor | None) -> torch.Tensor:
        """Multipolar clouds with cores and clouds, with each other, and their self-energies ``(B,)`` [Hartree]."""
        proj = self._projections(mu, theta)
        g = self.zv * self.dV - torch.einsum("bijl,bjl->bij", self.dT, pop)  # Phi'/R of core and clouds of j at cloud i
        e = -(g * self.R * proj[0]).sum((1, 2)) + 0.5 * self._pair_form(self.TT, proj).sum((1, 2))
        e = e + (self.c**3 / 96.0 * mu.square().sum(-1)).sum(-1)
        if theta is not None:
            h = self.zv * self.qV - torch.einsum("bijl,bjl->bij", self.qT, pop)  # Phi'' - Phi'/R
            e = e + 0.5 * (h * proj[3][0]).sum((1, 2)) + (self.c**5 / 960.0 * theta.square().sum((-1, -2))).sum(-1)
        return e

    def overlap_matrix(self, pop: torch.Tensor, mu: torch.Tensor | None, theta: torch.Tensor | None) -> torch.Tensor:
        """Softened overlap ``S_ij`` of the valence electron densities ``(B, n, n)`` [bohr^-3], symmetric, zero diagonal."""
        S = torch.einsum("bik,bijkl,bjl->bij", pop, self.OS, pop)
        if mu is None:
            return S
        proj = self._projections(mu, theta)
        cross = torch.einsum("bijl,bjl->bij", self.O1, pop) * proj[0]  # the electron cloud has moments -mu, -Q
        if theta is not None:
            cross = cross - 0.5 * torch.einsum("bijl,bjl->bij", self.O2, pop) * proj[3][0]
        return S + cross + cross.transpose(1, 2) + self._pair_form(self.OO, proj)


class InducedField:
    """Kernels of the induced-dipole Slater clouds of one batch, and the response built on them (sections 5, 6).

    Args:
        field: The permanent density (geometry, cores, clouds, multipolar clouds).
        a: Exponents of the induced clouds [1/bohr] ``(B, n)``.
        ladder: The ladder kernels.
        permanent: Build the kernels of :meth:`permanent_field` (not needed for the dispersion alone).

    Atomic units. ``t1``, ``t2`` ``(B, n, n)``: ``f1`` and ``R^2 f2`` of ``T(R; a_i, a_j)``, zero diagonal.
    """

    def __init__(self, field: MultipoleField, a: torch.Tensor, ladder: SlaterLadder, *, permanent: bool) -> None:
        self.field, self.a = field, a
        R, m2 = field.R, field.mask
        f1, f2 = ladder.coulomb(a[:, field.iu], a[:, field.ju], field.Rp, 2)
        both = torch.stack([f1, field.Rp * field.Rp * f2], dim=-1)
        self.t1, self.t2 = field.dense(both, both).unbind(-1)
        if permanent:
            ai = a[:, :, None]  # exponent of the induced cloud of atom i of the pair (i, j)
            self.dV = ladder.potential(ai, R, 1)[0] * m2  # V'/R at (R_ij; a_i): induced cloud i, core j
            self.dT = ladder.derivatives(ai[..., None], field.b[:, None, :, :], R[..., None], 1)[0] * m2[..., None]  # T'/R at (a_i, b_jl)
            if field.c is not None:  # not symmetric in the two atoms: every ordered pair
                f = ladder.coulomb(ai, field.c[:, None, :], R, 4 if field.rank == 2 else 2)
                self.m1, self.m2 = f[0] * m2, f[1] * R * m2  # f1 and R f2 at (a_i, c_j)
                if field.rank == 2:
                    self.m3 = f[2] * R * m2  # R^3 f3

    def permanent_field(self, pop: torch.Tensor, mu: torch.Tensor | None, theta: torch.Tensor | None) -> torch.Tensor:
        """Field of the permanent density of the other atoms averaged over the induced cloud of each atom ``(B, n, 3)``."""
        fld = self.field
        g = fld.zv * self.dV - torch.einsum("bijl,bjl->bij", self.dT, pop)
        out = torch.einsum("bij,bija->bia", g, fld.y)
        if mu is not None:
            bj = torch.einsum("bja,bija->bij", mu, fld.u)  # mu_j . u_ij
            out = out + torch.einsum("bij,bja->bia", self.m1, mu) + torch.einsum("bij,bija->bia", self.m2 * fld.R * bj, fld.u)
            if theta is not None:
                tj = torch.einsum("bjac,bijc->bija", theta, fld.u)  # Q_j . u_ij
                out = out + torch.einsum("bij,bija->bia", 0.5 * self.m3 * (tj * fld.u).sum(-1), fld.u) + torch.einsum("bij,bija->bia", self.m2, tj)
        return out

    def coupling(self, p: torch.Tensor) -> torch.Tensor:
        """``sum_{j != i} T_ij . p_j`` ``(B, n, 3)``: minus the field of the other induced clouds at each induced cloud."""
        u = self.field.u
        return -(torch.einsum("bij,bja->bia", self.t1, p) + torch.einsum("bij,bija->bia", self.t2 * torch.einsum("bija,bja->bij", u, p), u))

    def dipoles(self, drive: torch.Tensor, stiffness: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Induced dipoles ``(B, n, 3)`` after ``steps`` preconditioned conjugate-gradient steps, and the residual ``F - A p``.

        ``A p = stiffness p + coupling(p)``; ``drive`` is ``F`` ``(B, n, 3)``, ``stiffness`` is ``1/alpha`` ``(B, n)``.
        Start ``p = alpha F``; the returned residual is evaluated, not the recurrence.
        """
        inverse = (1.0 / stiffness)[..., None]
        stiffness = stiffness[..., None]
        p = inverse * drive
        r = -self.coupling(p)  # F - A p at p = alpha F
        z = inverse * r
        d = z
        rz = (r * z).sum((1, 2), keepdim=True)
        for _ in range(steps):
            q = stiffness * d + self.coupling(d)
            step = rz / ((d * q).sum((1, 2), keepdim=True) + CG_FLOOR)
            p = p + step * d
            r = r - step * q
            z = inverse * r
            rz_next = (r * z).sum((1, 2), keepdim=True)
            d = z + rz_next / (rz + CG_FLOOR) * d
            rz = rz_next
        if steps > 0:
            r = drive - stiffness * p - self.coupling(p)
        return p, r

    def dispersion(self) -> torch.Tensor:
        """``D_ij = tr[T_ij . T_ij]/6`` ``(B, n, n)`` [bohr^-6], zero diagonal: ``1/R^6`` of two point dipoles."""
        both = self.t1 + self.t2
        return (2.0 * self.t1 * self.t1 + both * both) / 6.0


class AtomResponse(nn.Module):
    """Per-atom response parameters of sections 5 and 6: species priors plus a zero-initialised linear head.

    Args:
        hidden: Width of the atom features.
        width: Prior exponents of the induced clouds per species code [1/bohr] ``(NUM_SPECIES,)``.
        electrons: Also predict the effective electron number of the dispersion.

    No random numbers are drawn at construction; the model starts on the priors.
    """

    def __init__(self, hidden: int, width: torch.Tensor, *, electrons: bool) -> None:
        super().__init__()
        self.electrons = electrons
        self.register_buffer("ref_width", width, persistent=False)
        self.weight = nn.Parameter(torch.zeros(3 if electrons else 2, hidden))  # rows: alpha0, exponent[, n]
        self.bias = nn.Parameter(torch.zeros(3 if electrons else 2))
        atom = torch.tensor(POLARIZABILITY_ATOM, dtype=torch.float64)
        intrinsic = atom / (1.0 - atom * width**3 / 48.0)  # alpha0 with 1/alpha0 + a^3/48 = 1/alpha at the prior exponent
        self.raw_polarizability = nn.Parameter(torch.log(torch.expm1(intrinsic)))
        self.width_shift = nn.Parameter(torch.zeros(NUM_SPECIES))  # exponent: prior * 2^tanh(shift + network)
        if electrons:
            self.raw_electrons = nn.Parameter(torch.tensor([math.log(math.expm1(v)) for v in ELECTRONS_EFFECTIVE], dtype=torch.float64))

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Exponent ``a`` [1/bohr], intrinsic stiffness ``1/alpha0`` [bohr^-3] and ``n`` (or ``None``), each ``(B, n)``."""
        out = nn.functional.linear(h, self.weight, self.bias)
        a = self.ref_width[z] * torch.exp(LN2 * torch.tanh(self.width_shift[z] + out[..., 1]))
        stiffness = 1.0 / nn.functional.softplus(self.raw_polarizability[z] + out[..., 0])
        return a, stiffness, nn.functional.softplus(self.raw_electrons[z] + out[..., 2]) if self.electrons else None


class Seam2(Potential):
    """See the module docstring.

    Args:
        clouds: Spherical Slater clouds per atom (1 or 2).
        channels: Moment channels ``C`` per ``l``.
        radial: Gaussian radial functions.
        hidden: MLP width.
        r_cut: Range of the network and of the charge transfer [Å].
        electrostatics: ``E_elst`` (and the transfer).
        multipoles: Highest rank of the multipolar cloud (0: none, 1: dipoles, 2: dipoles and quadrupoles).
        exchange: ``E_exch`` on every pair.
        transfer: Gated-hop pair transfers; ``False``: not built, every atom is neutral.
        transfer_steps: Newton steps of the transfer (0: closed form without the Coulomb coupling).
        gap_min: Floor ``D_min`` of the donor-acceptor gap [Hartree].
        tie_multipole: The multipolar cloud has the exponent of the first spherical cloud of its atom.
        roles: Species codes are the chemical roles of ``data.ROLES`` (selects the width priors).
        scale: Energy scale of the atom-energy head [eV].
        mu_max: Bound of the atomic dipole [e Å].
        q_max: Bound of the atomic second moment (Frobenius norm) [e Å^2].
        induction: ``E_ind``, self-consistent induced Slater dipoles on every atom (needs ``electrostatics``).
        induction_steps: Conjugate-gradient steps of the induced dipoles (0: ``p = alpha F``, not iterated).
        dispersion: ``E_disp`` on every pair (needs ``electrostatics`` or ``exchange``, which build the pair geometry).
        external_field: Read a uniform field ``graphs.field`` [V/Å] (needs ``electrostatics``).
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
        multipoles: int = 2,
        exchange: bool = True,
        transfer: bool = True,
        transfer_steps: int = 3,
        gap_min: float = 0.25,
        tie_multipole: bool = False,
        roles: bool = False,
        scale: float = 1.0,
        mu_max: float = 1.0,
        q_max: float = 1.0,
        induction: bool = False,
        induction_steps: int = 4,
        dispersion: bool = False,
        external_field: bool = False,
        dtype: torch.dtype = torch.float32,
        wrt=(),
    ) -> None:
        super().__init__()
        if clouds not in (1, 2) or multipoles not in (0, 1, 2):
            raise ValueError("clouds must be 1 or 2, multipoles 0, 1 or 2")
        if (induction or external_field) and not electrostatics:
            raise ValueError("induction and external_field need electrostatics")
        if dispersion and not (electrostatics or exchange):
            raise ValueError("dispersion needs electrostatics or exchange")
        C, K = channels, clouds
        self.C, self.K, self.r_cut, self.scale = C, K, r_cut, scale
        self.electrostatics, self.multipoles, self.exchange = electrostatics, multipoles, exchange
        self.transfer, self.transfer_steps, self.gap_min, self.tie_multipole = transfer and electrostatics, transfer_steps, gap_min, tie_multipole
        self.mu_max, self.q_max = mu_max / BOHR, q_max / BOHR**2  # e bohr, e bohr^2
        self.induction, self.induction_steps, self.dispersion, self.external_field = induction, induction_steps, dispersion, external_field
        ninv = C + 3 * C * C
        self.register_buffer("center", torch.linspace(0.5, r_cut, radial), persistent=False)
        self.gauss = (r_cut - 0.5) / (radial - 1)  # width of the radial Gaussians [Å]
        self.register_buffer("valence", torch.tensor(VALENCE), persistent=False)
        self.embed = nn.Embedding(NUM_SPECIES, 16)
        self.source = nn.Embedding(NUM_SPECIES, C)  # round-1 neighbour scalars
        self.mix = nn.Linear(hidden, C)  # round-2 neighbour scalars
        self.radial = nn.Parameter(torch.randn(2, 3, C, radial) / math.sqrt(radial))  # round, l, channel, k
        self.inv_scale = nn.Parameter(torch.zeros(2, ninv))
        silu = nn.SiLU
        self.feat1 = nn.Sequential(nn.Linear(16 + ninv, hidden), silu(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, hidden))
        self.feat2 = nn.Sequential(nn.Linear(hidden + ninv, hidden), silu(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, hidden))
        self.atom = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), silu(), nn.Linear(hidden, 1))
        # donor level, acceptor level, K split logits, K width shifts, C dipole and C quadrupole coefficients;
        # zero: the model starts on the priors
        self.density = nn.Linear(hidden, 2 + 2 * K + 2 * C)
        nn.init.zeros_(self.density.weight)
        nn.init.zeros_(self.density.bias)
        width = torch.tensor(WIDTH_ROLE if roles else WIDTH_ELEMENT, dtype=torch.float64)[:, None] * torch.tensor([1.0, 0.6][:K], dtype=torch.float64)
        split = torch.tensor([0.9, 0.1][:K], dtype=torch.float64).repeat(NUM_SPECIES, 1)
        split = split / split.sum(-1, keepdim=True)
        self.register_buffer("ref_width", width, persistent=False)
        self.register_buffer("ref_split", split, persistent=False)
        zv = torch.tensor(VALENCE, dtype=torch.float64)
        pop = zv[:, None] * split
        level = -0.5 * zv[:, None] * width + (slater_onsite(width[:, :, None], width[:, None, :]) * pop[:, None, :]).sum(-1)  # dE/dN_k
        onsite = (pop * (level - 0.5 * (slater_onsite(width[:, :, None], width[:, None, :]) * pop[:, None, :]).sum(-1))).sum(-1)
        #: on-site Coulomb energy of the reference atom of each species [eV]; ``graphs.energy`` excludes it
        self.register_buffer("onsite_ref", HARTREE * onsite, persistent=False)
        #: on-site potential ``g0 = sum_k f0_k dE/dN_k`` of the neutral reference atom [Hartree]
        self.register_buffer("onsite_level", (split * level).sum(-1), persistent=False)
        self.width_shift = nn.Parameter(torch.zeros(NUM_SPECIES, K))  # log(b / prior) at zero network output
        self.split_shift = nn.Parameter(torch.zeros(NUM_SPECIES, K))  # logits relative to the prior split
        self.multipole_shift = nn.Parameter(torch.zeros(NUM_SPECIES))  # multipole-cloud exponent: prior * 2^tanh(.)
        self.raw_K = nn.Parameter(torch.full((NUM_SPECIES, NUM_SPECIES), math.log(math.expm1(8.0))))
        self.raw_lambda = nn.Parameter(torch.tensor(math.log(0.46 / 0.54)))  # 0.5 + sigmoid -> 0.96
        # donor and acceptor parts of the gap [Hartree] by element (H, C, O; codes 1-3, 5-6, 8-9), softplus of these
        self.raw_donor = nn.Parameter(torch.tensor([math.log(math.expm1(v)) for v in LEVEL_DONOR]))
        self.raw_acceptor = nn.Parameter(torch.tensor([math.log(math.expm1(v)) for v in LEVEL_ACCEPTOR]))
        self.raw_hop = nn.Parameter(torch.tensor(math.log(math.expm1(7.8))))
        self.raw_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(0.71))))
        self.ladder = SlaterKernels()
        if induction or dispersion:  # the last module, built without random numbers: with both off nothing above changes
            self.response = AtomResponse(hidden, INDUCED_WIDTH * width[:, 0], electrons=dispersion)
        self.to(dtype)
        self.offset = nn.Parameter(torch.zeros(NUM_SPECIES, dtype=dtype))  # per-species energy origin [eV]
        self._derivative = Derivative(self.energy, wrt=wrt)

    # ----------------------------------------------------------------- network

    def _invariants(self, k: int, basis, u, uu, s):
        """Round ``k`` invariants ``(B, n, C + 3 C^2)``, the vector moments ``(B, n, C, 3)`` and the tensor moments ``(B, n, C, 3, 3)``."""
        g = torch.einsum("bijk,lck->lbijc", basis, self.radial[k]) * s[:, None]
        m0 = g[0].sum(2)
        m1 = torch.einsum("bijc,bija->bica", g[1], u)
        m2 = torch.einsum("bijc,bijad->bicad", g[2], uu)
        g1 = torch.einsum("bnca,bnka->bnck", m1, m1).flatten(-2)
        g2 = torch.einsum("bncad,bnkad->bnck", m2, m2).flatten(-2)
        g3 = torch.einsum("bnca,bnkad,bncd->bnck", m1, m2, m1).flatten(-2)
        inv = torch.cat([m0, g1, g2, g3], dim=-1) * torch.exp(self.inv_scale[k])
        return torch.asinh(inv), m1, m2

    @staticmethod
    def _bounded(raw: torch.Tensor, bound: float, dims: tuple[int, ...]) -> torch.Tensor:
        """``bound tanh(|raw|/bound) raw/|raw|`` with the norm over ``dims``; ``tanh(s)/s`` by its series below ``s^2 = 1e-4``."""
        q = raw.square().sum(dims, keepdim=True) / bound**2
        tiny = q < 1e-4
        root = torch.where(tiny, torch.ones_like(q), q).sqrt()
        return raw * torch.where(tiny, 1.0 + q * (-1.0 / 3.0 + q * (2.0 / 15.0 - q * (17.0 / 315.0))), torch.tanh(root) / root)

    def _hop(self, gap: torch.Tensor, t: torch.Tensor):
        """Floored gap ``Df``, transfer ``p = 1 - Df/r`` and ``r = sqrt(Df^2 + 4 t^2)`` of a two-level edge, and ``dDf/dD``."""
        w = 0.25 * self.gap_min
        arg = (gap - self.gap_min) / w
        df = self.gap_min + w * nn.functional.softplus(arg)
        r = (df * df + 4.0 * t * t).sqrt()
        return df, 4.0 * t * t / (r * (r + df)), r, torch.sigmoid(arg)

    def _transfer(self, field: SlaterField, frac, zv, cut, gap, t, level0):
        """Pair transfers: ``dN`` ``(B, n)``, donated electrons ``(B, n)``, ``E_hop`` ``(B,)`` [Hartree], residual ``(B,)`` [e].

        ``level0`` is ``g0(z)`` ``(n,)``; ``gap`` is ``D0`` and ``t`` the hopping, both ``(B, n, n)``.
        """
        r_max = (self.gap_min**2 + 4.0 * t * t).sqrt()
        p_max = 4.0 * t * t / (r_max * (r_max + self.gap_min))  # p at Df = D_min: the bound of p_ij
        cap = (1.0 + (p_max.sum(-1) / (0.9 * zv)) ** 4) ** -0.25  # (B, n): donor capacity, geometry only
        base = zv[:, None] * frac
        level = (frac * field.potential(base, torch.zeros_like(cap), cut)).sum(-1) - level0  # v at dN = 0
        s = torch.zeros_like(cap)
        if self.transfer_steps > 0:
            J = cut / field.R - cut * torch.einsum("bik,bijkl,bjl->bij", frac, field.tau, frac)
            J = J + torch.diag_embed(torch.einsum("bik,bikl,bil->bi", frac, field.T0, frac))
            eye = torch.eye(cap.shape[1], dtype=cap.dtype, device=cap.device)
        for step in range(self.transfer_steps + 1):
            v = level + torch.einsum("bij,bj->bi", J, s) if self.transfer_steps > 0 else level
            df, p, r, slope = self._hop(gap + v[:, None, :] - v[:, :, None], t)
            sent = cap[:, :, None] * p  # electrons from i to j
            dn = sent.sum(1) - sent.sum(2)
            if step < self.transfer_steps:
                weight = cap[:, :, None] * 4.0 * t * t / r**3 * slope
                weight = weight + weight.transpose(1, 2)
                lap = torch.diag_embed(weight.sum(-1)) - weight
                s = s - torch.linalg.solve(eye + lap @ J, (s - dn)[..., None])[..., 0]
        energy = (cap[:, :, None] * (gap * p - 4.0 * t * t / r)).sum((1, 2))
        return dn, sent.sum(2), energy, (s - dn).abs().amax(-1)

    # ------------------------------------------------------------------ energy

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` (network part) and ``graphs.energy`` ``(B,)`` [eV].

        Also ``atoms.charge`` [e], ``atoms.dipole`` [e Å], ``atoms.quadrupole`` [e Å^2] (traceless second
        moment), and with the transfer ``atoms.donated`` [e] (electrons an atom gives away, ``cap_i sum_j p_ij``)
        and, for ``transfer_steps > 0``, ``graphs.transfer_residual`` [e]. With ``induction`` or ``dispersion``:
        ``atoms.polarizability`` [Å^3] (``alpha_i``); with ``induction``: ``atoms.induced_dipole`` [e Å],
        ``graphs.induction_energy`` [eV], ``graphs.induction_residual`` [e Å] and ``graphs.induction_bound`` [eV]
        (upper bound of ``E_ind - min W``); with ``dispersion``: ``graphs.dispersion_energy`` [eV] and ``atoms.c6``
        [eV Å^6] (``C6_ii``). Reads ``atoms.pos`` [Å] and ``atoms.Z`` (every graph the same
        species sequence: the benchmark's static batches); no fragment ids. With ``electrostatics`` the energy
        excludes the reference on-site energy ``onsite_ref[Z].sum()`` of the composition.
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
        uu = u[..., :, None] * u[..., None, :] - torch.eye(3, dtype=x.dtype, device=x.device) / 3.0
        t = (r / self.r_cut).clamp(max=1.0)
        cut = (1.0 - t * t) ** 3 * mask  # C2 at r_cut
        basis = torch.exp(-0.5 * ((r[..., None] - self.center) / self.gauss) ** 2) * cut[..., None]

        inv, _, _ = self._invariants(0, basis, u, uu, self.source(z)[None].expand(B, -1, -1))
        h = self.feat1(torch.cat([self.embed(z)[None].expand(B, -1, -1), inv], dim=-1))
        inv, m1, m2 = self._invariants(1, basis, u, uu, self.mix(h))
        h = self.feat2(torch.cat([h, inv], dim=-1))
        atom = self.scale * self.atom(h)[..., 0] + self.offset[z]
        total = atom.sum(-1)

        if self.electrostatics or self.exchange:
            K, C = self.K, self.C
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
            c = mu = theta = None
            if self.multipoles > 0:
                c = b[..., 0] if self.tie_multipole else (self.ref_width[z, 0] * torch.exp(LN2 * torch.tanh(self.multipole_shift[z])))[None]
                mu = self._bounded(torch.einsum("bnc,bnca->bna", d[..., 2 + 2 * K : 2 + 2 * K + C], m1), self.mu_max, (-1,))
                if self.multipoles > 1:
                    theta = self._bounded(torch.einsum("bnc,bncad->bnad", d[..., 2 + 2 * K + C :], m2), self.q_max, (-1, -2))
            soften = 0.5 + torch.sigmoid(self.raw_lambda) if self.exchange else None
            field = MultipoleField(y / BOHR, zv, b, c, self.ladder, rank=self.multipoles, coulomb=self.electrostatics, soften=soften)
            au = torch.zeros_like(total)
            excess = torch.zeros_like(atom)  # N_i - Z_i
            if self.transfer:
                unit = torch.einsum("bik,bijkl,bjl->bij", frac, field.O, frac)  # overlap of the unit atom densities
                gamma = nn.functional.softplus(self.raw_gamma)
                hop = nn.functional.softplus(self.raw_hop) * cut * ((unit + EPS_OVERLAP) ** gamma - EPS_OVERLAP**gamma)
                donor = nn.functional.softplus(self.raw_donor[z] + d[..., 0])
                acceptor = nn.functional.softplus(self.raw_acceptor[z] + d[..., 1])
                gap = self.gap_min + donor[:, :, None] + acceptor[:, None, :]  # D0_ij: donor i, acceptor j
                level0 = self.onsite_level[z]
                excess, donated, e_hop, residual = self._transfer(field, frac, zv, cut, gap, hop, level0)
                au = au + e_hop - (level0 * excess).sum(-1)
                frame["atoms", "donated"] = donated.reshape(-1)
                if self.transfer_steps > 0:
                    frame["graphs", "transfer_residual"] = residual
            cloud0 = zv[:, None] * f0  # (n, K): the reference atom
            dcloud = excess[..., None] * frac + zv[:, None] * dfrac
            cloud = cloud0 + dcloud  # (B, n, K)
            if self.electrostatics:
                au = au + field.pair_energy(cloud, -excess) + field.onsite_difference(cloud0, dcloud, b0, db)
                if mu is not None:
                    au = au + field.multipole_energy(cloud, mu, theta)
            if self.exchange:
                kk = nn.functional.softplus(self.raw_K)[z[:, None], z[None, :]]
                kk = 0.5 * (kk + kk.T) * mask
                au = au + 0.5 * (kk * field.overlap_matrix(cloud, mu, theta)).sum((1, 2))
            if self.external_field:
                applied = frame["graphs", "field"] * (BOHR / HARTREE)  # (B, 3) [Hartree / (e bohr)]
                moment = torch.einsum("bn,bna->ba", -excess, x / BOHR)  # dipole of the permanent density [e bohr]
                if mu is not None:
                    moment = moment + mu.sum(1)
                au = au - (applied * moment).sum(-1)
            if self.induction or self.dispersion:
                a, stiffness, electrons = self.response(h, z)  # induced-cloud exponent, 1/alpha0, n
                alpha = 1.0 / (stiffness + a**3 / 48.0)  # isolated atom: intrinsic stiffness plus the cloud's Coulomb self-energy
                induced = InducedField(field, a, self.ladder, permanent=self.induction)
                frame["atoms", "polarizability"] = (BOHR**3 * alpha).reshape(-1)
                if self.induction:
                    drive = induced.permanent_field(cloud, mu, theta)
                    if self.external_field:
                        drive = drive + applied[:, None, :]
                    dipole, rest = induced.dipoles(drive, 1.0 / alpha, self.induction_steps)
                    e_ind = -0.5 * (dipole * (drive + rest)).sum((1, 2))  # W[p] = 1/2 p.A.p - p.F with A p = F - rest
                    au = au + e_ind
                    frame["graphs", "induction_energy"] = HARTREE * e_ind
                    frame["atoms", "induced_dipole"] = (BOHR * dipole).reshape(-1, 3)
                    frame["graphs", "induction_residual"] = BOHR * (alpha * rest.norm(dim=-1)).amax(-1)
                    frame["graphs", "induction_bound"] = HARTREE * 0.5 * (rest.square().sum(-1) / stiffness).sum(-1)
                if self.dispersion:
                    root = (alpha / electrons).sqrt()
                    c6 = 1.5 * alpha[:, :, None] * alpha[:, None, :] / (root[:, :, None] + root[:, None, :])
                    e_disp = -0.5 * (c6 * induced.dispersion()).sum((1, 2))
                    au = au + e_disp
                    frame["graphs", "dispersion_energy"] = HARTREE * e_disp
                    frame["atoms", "c6"] = (HARTREE * BOHR**6 * 0.75 * alpha * (alpha * electrons).sqrt()).reshape(-1)
            total = total + HARTREE * au
            frame["atoms", "charge"] = (-excess).reshape(-1)
            if mu is not None:
                frame["atoms", "dipole"] = (BOHR * mu).reshape(-1, 3)
            if theta is not None:
                frame["atoms", "quadrupole"] = (BOHR**2 * theta).reshape(-1, 3, 3)
        frame["atoms", "energy"] = atom.reshape(-1)
        frame["graphs", "energy"] = total
        return frame
