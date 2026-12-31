# Torsion / pi-twist for the atom-pinched trace functional — report (2026-12-25)

Scope: paper + numpy checks only. Scripts in this directory (`lib.py`, `t1`…`t11`), each < 5 min.
Energies are per spin; "canonical" = max over mu of [Omega(mu) + mu N]; X = H − mu.
No web search was run: the prior-art section is from memory and unverified.

## 1. Result in one paragraph

Quantitative torsion is obtained by a new rigorous hierarchy that contains the atom-pinched functional as its
lowest, un-optimised member. At the level where the auxiliary matrix Lam has atom blocks plus bonded-pair blocks
("bond*"), toy ethylene is reproduced to 4 decimals at every twist angle and toy C4H6 to 0.4 meV in the torsion
profile (22 meV absolute out of 218 eV). It stays a lower bound and stays exact in the perfect-pairing limit.
The price: it is a convex self-consistent solve, not a fixed closed form. No fixed-cost closed form that I tested
is quantitative. The review's Krylov-2 hierarchy is a valid bound but gives a wrong-sign torsion dip under the
canonical protocol.

## 2. The construction

For any symmetric positive definite Lam (same size as X):

    Tr|X| <= G(Lam) = 1/2 Tr Lam + 1/2 Tr(X U),   where  Lam U + U Lam = 2 X          (1)
    E_loc = 1/2 Tr X − 1/2 min_{Lam in pattern} G(Lam)  <=  E_exact

- Equality at Lam = |X| (checked: 1e-14). U at the optimum is 1 − 2 rho: bond orders and charges come for free,
  N = 1/2 Tr(1 − U), and forces are Hellmann–Feynman (dE/dH = rho = (1 − U)/2 by the envelope theorem; no back-propagation
  through the solver).
- Equivalent primal ("hopping-share") form: split X = sum_c (R_c + R_c^T), R_c supported on the rows of cluster c:

      Tr|X| <= 2 sum_c ||R_c||_*                                                        (2)

  Overlapping clusters are allowed. Double counting is avoided by *splitting* the Hamiltonian, not by
  inclusion–exclusion. The old atom-pinched functional is (2) with atom clusters and the fixed symmetric split
  R = X/2; equivalently (1) with Lam_i = sqrt([X^2]_ii) but with 1/2(1/l_a + 1/l_b) in place of 2/(l_a + l_b).
- Hierarchy by the sparsity pattern of Lam:
  - star*: atom blocks only. Lyapunov equation is then one 4x4 Sylvester solve per bond (local).
  - bond*: plus blocks for bonded pairs.
  - nbh*: plus blocks for pairs sharing a neighbour.
  - full Lam: exact tight binding.
- A fully local companion bound, valid for any symmetric U and PSD Lam (no Lyapunov solve):

      Tr|X| <= 1/2 Tr Lam + 1/2 Tr(Lam U^2) + sum_i ||row_i( X − (Lam U + U Lam)/2 )||_*    (3)

## 3. Proven vs only observed

Proven (short arguments, each also checked on random matrices with no violation, `t7_checks.py`):
- (2): triangle inequality for the nuclear norm, twice.
- (1): weak duality, Tr|X| = max_{U^2<=1} Tr(UX) <= max_U [Tr(UX) − 1/2 Tr Lam(U^2 − 1)] = G(Lam).
- Ordering E_atom <= E_star* <= E_bond* <= E_nbh* <= E_exact (nested patterns; harmonic <= arithmetic mean).
- Exact in the perfect-pairing limit (sandwiched between atom level and exact).
- Canonical version stays a bound (max over mu of lower bounds).
- (3): AM–GM, ||Lam U||_* <= 1/2 (Tr Lam + Tr U Lam U), plus triangle inequality for the residual.
- star* is exact for any 4-site chain with arbitrary central hopping (hand derivation: E = −sqrt(4 + c^2)).
- Krylov-2 on M (review 6.1): T_i <= T_i^(2) <= T_i^(1) holds (operator Jensen); confirmed on 300 random cases.

Derived but not separately tested: convexity of G in Lam (matrix-fractional function), hence a unique minimum
value; equality of (1) and (2) at the optimum (strong duality); error second order in the discarded part of |X|.

Only numerically observed:
- bond* is essentially exact for the two sp toy molecules; nbh* is exact to 4 decimals for hexatriene,
  octatetraene, benzene, cyclobutadiene, naphthalene, biphenyl at all twists, and C4H6.
- Smoothness in geometry was not tested for the share hierarchy.

## 4. Numbers

Toy ethylene twist, canonical, eV relative to planar (`t2_ethylene.py`, `t9_canon.py`):

| phi | exact | atom | pair2 | merged CC | chan (rev. 6.2) | Krylov-2 | Krylov-3 | star* | bond* |
|---|---|---|---|---|---|---|---|---|---|
| 30 | +0.1535 | 0 | +0.0370 | −0.3077 | −0.0465 | −0.1023 | +0.1341 | +0.0690 | +0.1535 |
| 60 | +0.5962 | 0 | +0.1290 | −0.5078 | +0.1410 | +0.1856 | +0.5256 | +0.2245 | +0.5962 |
| 90 | +1.2707 | 0 | +0.1845 | −0.5756 | +0.2368 | +0.3970 | +1.1371 | +0.3154 | +1.2707 |
| planar abs (exact −119.8397) | | −122.7604 | −119.9505 | −121.6691 | −120.5164 | −119.9524 | −119.8533 | −122.1582 | −119.8397 |

Same molecule at fixed mu = −9.0 eV (mid-gap) (`t11_eth_fixedmu.py`); 85° instead of 90° because the gap closes:

| phi | exact | atom | merged CC | pair2 | chan | Krylov-2 | Krylov-3 | star* | bond* |
|---|---|---|---|---|---|---|---|---|---|
| 30 | +0.1535 | 0 | 0 | +0.0827 | +0.0950 | +0.1026 | +0.1439 | +0.1777 | +0.1535 |
| 60 | +0.5962 | 0 | 0 | +0.2480 | +0.2850 | +0.3596 | +0.5557 | +0.6637 | +0.5962 |
| 85 | +1.1461 | 0 | 0 | +0.3282 | +0.3771 | +0.5307 | +1.0242 | +0.9318 | +1.0920 |

The protocol matters a lot: star* gives 25–45 % of the barrier canonically but 80–115 % at fixed mid-gap mu;
Krylov-2 changes sign between the two.

Toy C4H6 (22 orbitals), twist about the central C–C:

| phi | exact | atom (canon.) | pair2 (canon.) | Krylov-2 (canon.) | Krylov-3 (canon.) | star* (canon.) | bond* (mid-gap mu) | nbh* (mid-gap mu) |
|---|---|---|---|---|---|---|---|---|
| 30 | +0.0412 | 0 | +0.0070 | −0.1287 | −0.1351 | +0.0461 | +0.0408 | +0.0412 |
| 60 | +0.1264 | 0 | +0.0212 | −0.0382 | −0.0313 | +0.1413 | +0.1262 | +0.1264 |
| 90 | +0.1706 | 0 | +0.0284 | +0.0254 | +0.0480 | +0.1901 | +0.1705 | +0.1706 |
| planar abs (exact −218.4635) | | −224.0760 | −218.7712 | −219.0824 | −218.5384 | −222.9366 | −218.4859 | −218.4635 |

(bond*/nbh* were run at the exact mid-gap mu of each geometry, `t4_c4h6.py`; their canonical values lie between
those numbers and exact, so the canonical torsion error of bond* is at most 22 meV. Not run canonically: too slow.)

pi systems, mu = 0 (`t1_pi.py`, `t3_clusters.py`):

| system | exact | atom | pair2 | Krylov-2 | Krylov-3 | star* = bond* | nbh* |
|---|---|---|---|---|---|---|---|
| butadiene | −2.2361 | −2.4142 | −2.2678 | −2.2361 | −2.2361 | −2.2361 | −2.2361 |
| hexatriene | −3.4940 | −3.8284 | −3.5936 | −3.5397 | −3.4940 | −3.6056 | −3.4940 |
| benzene | −4.0000 | −4.2426 | −3.9775 | −4.0000 | −4.0000 | −4.2426 | −4.0000 |
| cyclobutadiene | −2.0000 | −2.8284 | −2.4749 | −2.0000 | −2.0000 | −2.8284 | −2.0000 |
| naphthalene | −6.8416 | −7.3889 | −6.8642 | −6.9160 | −6.8486 | −7.3405 | −6.8416 |
| butadiene twisted 30/60/90 | −2.1794 / −2.0616 / −2.0000 | −2.3229 / −2.1180 / −2.0000 | −2.2008 / −2.0652 / −2.0000 | exact | exact | exact | exact |
| biphenyl 0 | −8.1917 | −8.8031 | −8.1901 | −8.2379 | −8.2001 | −8.6569 | −8.1917 |
| biphenyl 90 | −8.0000 | −8.4853 | −7.9550 | −8.0000 | −8.0000 | −8.4853 | −8.0000 |
| biphenyl twist barrier | +0.1917 | +0.3178 | +0.2351 | +0.2379 | +0.2001 | +0.1716 | +0.1917 |
| C8 ring (kill test) | −4.8284 | −5.6569 | −5.3033 | −5.2263 | −4.8284 | −5.6569 | −4.8990 |
| C4 + C4 (kill test) | −4.0000 | −5.6569 | −4.9497 | −4.0000 | −4.0000 | −5.6569 | −4.0000 |
| C4, one sign flipped | −2.8284 | −2.8284 | −2.8284 | −2.8284 | −2.8284 | −2.8284 | −2.8284 |

Kill test (review section 9): atom, star* and bond* cannot tell C8 from C4+C4 (0.828 exact difference; they give 0).
Krylov-2, pair2 and nbh* can. The sign-flipped 4-ring is not a discriminating test here: X^2 is diagonal for it, so
every method is exact; what fails is the *unflipped* ring (cyclobutadiene row).

Review candidate (b), environment-dependent pi hopping, atom-pinched on the modified H' (`t6_envhop.py`), ethylene:

| alpha | 30 | 60 | 90 |
|---|---|---|---|
| exact, original H | +0.1535 | +0.5962 | +1.2707 |
| 0.01 | +0.0723 | +0.2302 | +0.3184 |
| 0.05 | +0.1264 | +0.4214 | +0.6109 |
| 5 (saturated) | +0.1381 | +0.4656 | +0.6879 |

Right sign, cheap, 54 % of the barrier at saturation with t = pp-pi; shape is sin^2-like, too flat near 90°.
The amplitude is a fit parameter, so this is a fitted fix, not a derivation. It also changes the exact TB of H'
(+1.55 at 90° instead of +1.27).

## 5. Why merging the two carbons gives the wrong sign

Checked facts (`t7_checks.py`, `t11`): at mu = e_p (so d = e_p − mu = 0) the merged-block value is exactly
twist-independent; Tr M_BB and the discarded weight ||M_B,H||_F are twist-independent at any mu. So the wrong sign
arises only through d != 0 at the canonical mu, and only through how the spectrum of M_BB is redistributed.

Interpretation (consistent with those facts, not proven): the only off-diagonal element of M that involves the pi
orbital inside the block is 2 d t_pi. Planar, it couples the two degenerate pi orbitals and corrects their value
fully, from 2 sqrt(d^2 + t^2) to the exact 2 max(|d|, |t|). Twisted, the same element couples pi(C1) to the in-plane
p of C2, whose diagonal of M is large because of the C–H bonds, so the correction is suppressed and the pi orbital
keeps the over-bound atom-level value. The competition for that in-plane p orbital lives in the discarded
M_{pi(C1),H} blocks. Merging therefore fixes the planar geometry more than the twisted one.

## 6. Cost per atom

| method | dense work | range | iterations |
|---|---|---|---|
| atom-pinched | one 4x4 sqrt per atom | 1 hop | none |
| env-dependent hopping (b) | + one 3x3 inverse per bond end | 1 hop | none |
| pair2 | + 4x4 rotations per pair within 2 hops | 2 hops | none |
| Krylov-2 on M | 8x8 eig per atom, moments to X^6 | 3 hops | none |
| Krylov-3 on M | 12x12 eig per atom, moments to X^10 | 5 hops | none |
| star* | 4x4 eig per atom + 4x4 Sylvester per bond, per iteration | 1 hop per iteration | about 5 quasi-Newton steps to 6 meV, 10 to 0.3 meV (ethylene, 60°); the simple monotone update Lam_i <- sqrt(Lam_i [U^2]_ii Lam_i) is much slower (butadiene still 0.034 |beta| off after 8 sweeps) |
| bond* | Lyapunov solve is no longer blockwise: an inner sparse linear solve per outer step | grows with solve | 20 outer steps to 10 meV, 50 to 0.2 meV with crude L-BFGS (ethylene, 60°) |

bond* is in practice an O(N) relaxed density-matrix solver with a guaranteed bound, not a "one small matrix per
atom" potential.

## 7. Negative results

- Krylov-2 (review 6.1): valid bound, excellent for pi energies, but canonical torsion has a wrong-sign dip
  (−0.18 eV at 15° in ethylene, −0.13 eV at 30° in C4H6). Cause: planar pi level is exact by symmetry, canonical mu
  sits on it (mu* = −10.55), and moves 0.8 eV within the first 5° (`t10_krylov_cont.py`). At fixed mid-gap mu it
  has the right sign, 60–67 % of the barrier.
- Krylov-3: 89 % for ethylene, wrong sign for C4H6 at 30/60°, and a 4 meV jump between phi = 0 and 0.01°
  (rank deflation of the block Krylov space at symmetric geometries).
- Scalar-channel bound (review 6.2): 19–24 % of the ethylene barrier, wrong sign at 30° and in C4H6.
- Bond-centred inclusion–exclusion: C–H merged blocks carry no torsion, so it reduces to merged-CC minus atom,
  i.e. the wrong sign (argued, not separately run).
- Closed-form Lam (first-order sqrt, or averaged cluster sqrt) inside the rigorous G: absolute error drops from
  7.4 to 0.6–0.9 eV (C4H6) but torsion is 35–75 % (ethylene) or overshoots by 30–45 % (C4H6) (`t5_closed.py`).
- Local bound (3) with U truncated to 1 or 2 hops: useless (worse than atom level or wrong-sign torsion); 3 hops
  needed. U was truncated, not re-optimised, so this is a pessimistic test.
- star* + one second-order step in the off-diagonal Lam blocks (`t8_newton.py`): absolute error 0.1–1.5 eV,
  torsion errors of 10–100 meV, not a bound, and the stepped Lam is often not positive definite.
- star* and bond* give no improvement at all for uniform rings (benzene, C4, C8): aromatic delocalisation needs
  same-sublattice (second-neighbour) blocks of Lam, i.e. nbh*.

## 8. Remaining failures / open points

- No fixed-cost closed form is quantitative for the double-bond twist. Best cheap options: star* (5–10 local
  iterations; right sign everywhere tested; C4H6 within 12 %, ethylene 25–45 % canonical) or the fitted hopping (b).
- Canonical vs fixed-mu protocol changes cheap-method torsion by factors of 2–3 and can flip signs.
- 90° ethylene (zero gap) is exact only for bond* under the canonical protocol.
- Convergence rate of the share solve on larger molecules, smoothness, and behaviour with a learned (non-optimal)
  Lam are untested. Any Lam gives a bound, and the error is second order in Lam, so predicting Lam with a network
  and evaluating (1) is a natural next test.
- C8 at nbh*: −4.899 vs −4.828; larger rings need longer range.

## 9. Closest prior art (from memory, not searched)

- Anderson's lower bound (1951): E0(sum_c H_c) >= sum_c E0(H_c). (2) is that bound for the one-body band energy
  with an optimised partition.
- Variational form of the trace norm, ||X||_* = min_Lam 1/2 Tr(Lam + Lam^-1 X X^T) (multi-task learning
  literature); overlapping-group / latent nuclear-norm decompositions. The symmetric Lyapunov form (1) with a
  sparse Lam as a hierarchy for band energies I have not seen.
- Relaxed-idempotency density-matrix minimisation (Li–Nunes–Vanderbilt; the SDP paper cited in the notes):
  the dual of (1) is max Tr(UX) under local contraction constraints, i.e. pinched idempotency [rho^2]_ii <= rho_ii.
- Block bond-order potentials (Ozaki, Aoki, Pettifor) for the Krylov candidates; environment-dependent
  tight binding for candidate (b).
