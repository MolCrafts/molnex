# Pauli-determinantal Lewis ensemble (PDLE): a valence-bond / matching-statistics short-range energy

Independent VB-angle study. Toy models only (Heisenberg, Hubbard, Hueckel, sp tight-binding stars), no training, no real molecules.
Scripts (each < 2 min, run with `OMP_NUM_THREADS=1`): `vb_lib.py`, `t1_identities.py`, `t2_heisenberg.py`, `t3_hubbard.py`,
`t3b_homogeneous.py`, `t4_angles.py`, `t5_twist.py`, `t5_charges.py`, `t6_locality.py`.

## 1. Construction

Physical principle: an electron can be singlet-paired with only one partner (monogamy), and electron pairs on one atom must occupy
orthogonal orbitals (Pauli). The energy is the free energy of the ensemble of all partial Lewis structures that obey both.

* Atom i carries an orbital space V_i (H: s, dim 1; C/N/O: s(+)p, dim 4). O(3) acts as 1(+)R, so no local frame is needed.
* A bond (i,j) has a half-bond vector at each end, u = (a, b n_ij) in V_i (sigma), and a weight w_ij(r) >= 0. General case: a 4x4
  Slater-Koster-shaped amplitude block T_ij (sigma + pi), H = the block matrix of all T_ij.
* Partition function over bond subsets B, with a Gram-determinant (Pauli) factor per atom:

      Z = sum_B  prod_{e in B} w_e  prod_i det Gram_i(B_i)          (rank-1 bonds)
      Z = < det(1 - i H_phi) >_{U(1) phase phi_ij on every bond}     (general blocks; same thing)

* Energy, two variants:
  * single slice: `E = E_rep(pairwise) - theta ln Z`, `w_e = exp(D_e(r)/theta) - 1` (Mayer form, so an isolated bond returns exactly D_e).
  * scale-covariant: `E = -(sin(pi/p)/pi) Int_0^inf dx ln Z[w_e = (D_e/x)^p]`, homogeneous of degree 1 in D, one dimensionless p.
* Electron counting / lone pairs: vertex generating function `G_i(z) = det(1 + z^2 Xi^2 + z Xi^{1/2} M_i Xi^{1/2})`,
  `M_i = sum_j w_ij m_j u_ij u_ij^T`, `Xi = diag(xi_s, xi_p, xi_p, xi_p)`, `xi = exp(-eps/theta)`. The coefficient of z^{n_i} (a mixed
  discriminant, obtained from 9-16 4x4 determinants at roots of unity) is the weight with n_i electrons on atom i: z^2 = lone pair, z = bond electron.
* Local evaluation: cavity recursion `m_{j->i} = u^T (1 + M_j^{without i})^{-1} u`, then
  `ln Z = sum_i ln det(1 + M_i) - sum_(ij) ln(1 + w_ij m_{i->j} m_{j->i})`.
* Observables by differentiation: Pauling-type bond orders `d lnZ / d ln w_e`, populations `n_i = dE/d eps_i`.

## 2. Proven (and numerically confirmed) vs only observed

Proven, confirmed to 1e-8 or better:
1. Tree identity: on any atom-tree, `Z = det(1 - iH) = det(1 + H^2)^{1/2}`; the cavity formula is exact (t1 a,b).
2. Gauge-average identity on loopy graphs (matrix-site version of Godsil-Gutman); checked on triangle and square with mixed 4-/1-dim sites (t1 c).
3. Valence saturation: more than dim V_i pairs at one atom has weight exactly 0 (rank). ln det(1 + 50 M) for AH_n: increments 4.6, 4.6, 4.4, 4.3 for n=1..4, then 0.85, 0.75 for n=5,6 (t4).
4. AH4: the four-bond weight is proportional to the squared volume of the ligand tetrahedron, so Td is the maximum for any s:p ratio. Numerical minimum 54.72 deg (Td = 54.74) (t4).
5. AH2 with two lone pairs, closed form: `cos(theta*) = -(a/b)^2 exp(-Delta_sp/theta)`. Numeric vs formula: 127.33/127.34, 111.67/111.58, 104.50/104.48, 97.83/97.78, 91.00/91.05 (t4).
6. Star law of the scale-covariant variant: `E_star = -||D||_p` (p-norm; p=2 is the Hueckel/second-moment square root). Check: -1.392618 both ways (t3b).
7. Coulson-type identity: `sum|eps_k| = (2/pi) Int dx ln Z_match(t^2/x^2)` on trees; on rings the difference is the topological resonance energy (benzene +0.2726, cyclobutadiene -1.2263, triangle +0.5359) (t1 d).
8. Hubbard dimer, all U: `U/2 - sqrt(U^2/4+4t^2) = -(2/pi) Int dx ln(1 + t^2/(x^2+U^2/16))` (t1 e).
9. Size-extensive (Z factorises), smooth (Z is a positive polynomial in smooth weights), rotation/permutation invariant.
10. If every weight is a positive log-convex function of the site potentials, E is concave in them (closure of log-convexity under sums and products).

Observed only:
* Concavity with the Mayer (-1) weights actually used: largest Hessian eigenvalue 8.6e-10 over 60 random 4-ring samples. Not proven.
* Cavity depth: saturated sigma skeleton (hexane-like tree, 20 atoms) exact to 1e-13 after 1 sweep; dimerised chain 8.7e-3 / 2.2e-4 per site at depth 2 / 3.
* Midpoint of two rigorous bounds (Anderson site-star lower bound, perfect-pairing upper bound) is exact for all stars (provable from the formulas) and within 0.4% on the chains tested; 4-8% off on rings.

## 3. Tables vs exact

Heisenberg VB model `H = -sum K P_singlet`, units K. LEWIS = single slice, theta = 0.4103 K fitted on linear H3. PLEWIS = scale-covariant, p = 1.7095 fitted on linear H3. signed = cycles kept (|det|).

| case | exact | Anderson lb | PP ub | LEWIS | PLEWIS | signed |
|---|---|---|---|---|---|---|
| H3 linear (allyl) | -1.5000 | -1.7500 | -1.2500 | -1.5000 | -1.5000 | -1.5000 |
| H3 triangle | -1.5000 | -2.2500 | -1.5000 | -1.9042 | -1.9015 | -2.1250 |
| H4 linear (butadiene) | -2.3660 | -2.5000 | -2.2500 | -2.3019 | -2.3254 | -2.3254 |
| H4 square (CBD) | -3.0000 | -3.0000 | -2.5000 | -2.7790 | -2.7823 | -2.2500 |
| H4 tetrahedron | -3.0000 | -4.0000 | -3.0000 | -3.4436 | n/a | n/a |
| benzene | -4.3028 | -4.5000 | -3.7500 | -4.0980 | -4.1234 | -4.2500 |
| hexatriene | -3.7436 | -4.0000 | -3.5000 | -3.6330 | -3.6741 | -3.6741 |
| star-3 | -2.0000 | -2.5000 | -1.5000 | -1.9042 | -1.9015 | -1.9015 |
| star-4 | -2.5000 | -3.2500 | -1.7500 | -2.2660 | -2.2500 | -2.2500 |
| naphthalene | -7.5200 | -8.0000 | -6.5000 | -7.1417 | -7.1627 | -7.3415 |

H + H2 collinear exchange (K12 = 1-s, K23 = s): exact -0.9272 / -0.8307 / -0.7500 at s = 0.1 / 0.25 / 0.5; LEWIS -0.9406 / -0.8688 / -0.8176; p-norm -0.9122 / -0.8151 / -0.7500.

Hubbard, units t, calibrated only on the exact dimer plus linear H3 (PLEWIS p = 2.000, 1.791, 1.732, 1.712 at U/t = 0, 2, 4, 8):

| U/t | case | exact | PLEWIS | signed |
|---|---|---|---|---|
| 0 | butadiene / CBD / benzene | -4.4721 / -4.0000 / -8.0000 | -4.4721 / -5.2263 / -7.7274 | -4.4721 / -4.0000 / -8.0000 |
| 4 | butadiene / CBD / benzene | -1.9531 / -2.1027 / -3.6687 | -1.9192 / -2.2915 / -3.3953 | -1.9192 / -1.8443 / -3.5011 |
| 8 | butadiene / CBD / benzene | -1.1172 / -1.3202 / -2.0481 | -1.0974 / -1.3126 / -1.9453 | -1.0974 / -1.0608 / -2.0051 |
| 4 | H3 triangle / star-3 / star-4 | -1.2749 / -1.6272 / -2.0000 | -1.5621 / -1.5621 / -1.8443 | -1.7506 / -1.5621 / -1.8443 |

Bond angles, exact sp tight-binding star (t_ss = t_sp = 2, eps_H = -1) vs ensemble (a = b, theta = 2):

| system | Dsp=1 TB / ens | Dsp=4 TB / ens | Dsp=8 TB / ens |
|---|---|---|---|
| AH2 4e (BeH2-like) | 180.0 / 180.0 | 180.0 / 180.0 | 180.0 / 180.0 |
| AH2 6e (singlet CH2-like) | 117.5 / 152.5 | 95.0 / 105.3 | 90.5 / 92.2 |
| AH2 8e (H2O-like) | 117.5 / 127.3 | 95.0 / 97.8 | 90.5 / 91.0 |
| AH3 6e (BH3-like), HAH | 120.0 / 120.0 | 120.0 / 120.0 | 120.0 / 120.0 |
| AH3 8e (NH3-like), HAH | 119.2 / 120.0 | 96.4 / 97.8 | 91.3 / 91.1 |
| AH4 8e, polar angle | 54.72 / 54.72 | 54.72 / 54.72 | 54.72 / 54.72 |

Torsion (units theta, ln w_sigma = 6, ln w_pi = 3, ln w_CH = 5): ethylene twist 0 / 30 / 60 / 90 deg gives 0 / 0.27 / 1.22 / 2.80 with pi order 0.95 -> 0.24. The pi direction is never specified; it is what the Pauli determinant leaves free.

Charges, Hubbard U/t = 4 with site energies, bond weight from the exact heteronuclear dimer, theta not refitted:

| system | n exact | n ensemble |
|---|---|---|
| A-B dimer, t = 1 / 0.3 / 0.05 | 1.1471 / 1.0339 / 1.0011 | identical (by construction; integer charges at dissociation) |
| A-B-A | 0.938, 1.123, 0.938 | 0.939, 1.122, 0.939 |
| A-B-A-B | 0.898, 1.111, 0.889, 1.102 | 0.917, 1.111, 0.889, 1.083 |
| push-pull butadiene | 1.080, 0.946, 1.054, 0.920 | 1.057, 0.943, 1.057, 0.943 |
| (AB)3 ring | 0.870 / 1.130 | 0.897 / 1.103 |
| star AB3 | 1.187, 0.938 x3 | 1.186, 0.938 x3 |

## 4. Cost per atom

One 4x4 solve per directed bond per cavity sweep, one 4x4 log-det per atom, 9-16 4x4 determinants for the electron-count projection.
Sweeps needed: 1-2 on saturated sigma frameworks. The scale-covariant variant multiplies this by the number of quadrature nodes in x
(not benchmarked; the integrals here used adaptive quadrature). No global diagonalisation.

## 5. Electrostatic coupling

Site potentials enter the bond weights through the exact two-site energy `E2(eps_i + phi_i, eps_j + phi_j)`; charges are
`q_i = Z_i - dE/d eps_i`. Concavity of E in the potentials makes the Legendre transform E*(q) convex, so `E*(q) + 1/2 q J q` has a
unique minimum (no short-range polarisation catastrophe). Finding that minimum with a long-range J still needs a linear/Newton solve, as in charge equilibration.

## 6. Failures

1. Frustrated odd rings of single-electron centres: H3 triangle overbound by 27% (Heisenberg), 12-25% (Hubbard, U/t = 0-8); tetrahedron 15%. Along the H3 bend the exact energy is flat at -1.5 while the model falls monotonically to -1.90. Any positive-weight ensemble has this defect; keeping the cycle sign makes it worse (-2.125).
2. Aromatic vs antiaromatic: the positive ensemble is blind. Ring-closure energy at U = 0: exact -1.012 (6-ring) vs +0.472 (4-ring); LEWIS -0.681 vs -0.721. The signed variant is exact at U = 0 but over-penalises the 4-ring at strong correlation (Heisenberg square -2.25 vs -3.00).
3. Single-slice theta is not a constant: the H3 fit gives theta/D = 0.75, 0.94, 1.01, 1.04 at U/t = 0, 2, 4, 8. The scale-covariant variant removes theta, but p still runs from 2.0 to 1.71 with U.
4. Conjugation too weak in the single slice at strong weights: butadiene central pi order 0.044 and torsion barrier 0.036 theta (1.3% of the ethylene barrier); bond singlet probabilities 0.356 vs exact 0.500 (butadiene centre), 0.614 vs 0.717 (benzene).
5. Stars are underbound: star-3 by 4-5%, star-4 by 8-10%.
6. Ethylene twist is not sin^2: max deviation 0.88 of a 2.80 barrier (too flat at small angle, too steep near 90 deg).
7. The cavity evaluation misses ring resonance: intrinsic error 0.04-0.09 theta per atom on benzene, 0.09-0.15 on the square, at strong weights, regardless of depth. With naive initial messages uniform rings also converge slowly (1.3 per atom at depth 4, w = 400); a local closed-form initial guess removes that. Explicit ring loop corrections were not tested.
8. Charge response is too stiff in soft modes: smallest non-zero Hessian eigenvalue 0.010-0.057 vs exact 0.036-0.108.
9. The low-Dsp angle of the 6-electron AH2 case is far off (152.5 vs 117.5).
10. The cavity recursion is, computationally, a fixed-function message-passing scheme with d rounds.

## 7. Prior art and novelty verdict

Known ingredients: Heilmann-Lieb monomer-dimer theory; Godsil-Gutman (matching polynomial = expected characteristic polynomial of
random signings); Coulson integral formula and Aihara / Gutman-Milun-Trinajstic topological resonance energy (my TRE numbers
reproduce the literature values); the RE ~ ln K rule (Wilcox, Swinborne-Sheldrake) and Klein-type resonating-VB treatments;
Bayati et al. correlation decay for matchings; Rokhsar's large-N result that dimer coverings are the mean-field ground states;
Pauling hybrid orthogonality; Carlsson's matrix moment descriptions of angular forces.

Not found in six web searches (a search, not a literature review): (a) Gram-determinant / mixed-discriminant vertex weights with electron-count projection as the source of
saturation and Walsh-type angles; (b) the fugacity-integrated ensemble and its p-norm star law; (c) exact-dimer Mayer weights as a
concave charge-coupling device; (d) any of this used as an interatomic potential.

Verdict: partially new. The combinatorial reading and the closed forms (items 4-6 of section 2) appear to be new. But on trees the
whole object equals tight binding evaluated at imaginary energy with a logarithmic spectral function, and its local evaluation is a
cavity recursion, so a critic can fairly call it a diagonalisation-free tight-binding / bond-order relative. It does not, as it
stands, solve frustration or the 4n / 4n+2 rule in one functional. The most reusable pieces are the Pauli-Gram vertex (frame-free
saturation and angles from 4x4 determinants), the p-norm monogamy law, and the concave exact-dimer charge coupling.
