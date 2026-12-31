# Delocalisation at fixed local cost: cavity reference + loop holonomies ("Bethe–zeta", BZ) and a closed-form certificate

Scope: derivation + numpy checks against exact Hueckel (and one matrix-valued identity check). No training.
Scripts here: `lib.py`, `t0`…`t6` (`*.out` are their outputs; each < 40 s, single thread).
Units |beta| = 1, both spins, E = 2 Σ_occ ε. X = H − μ.

## 1. Verdict

- Aromatic vs antiaromatic and the chain limit are both obtained by changing the *reference*: not atoms or bonds, but the
  universal cover (tree) of the molecular graph, solved by a local cavity recursion on the imaginary-frequency axis, plus
  one gauge-invariant holonomy term per ring whose coefficient is derived, not fitted.
- Every uniform ring (C4 … C20), C8 vs 2×C4, and every molecule with one ring per ring system (pyridine, fulvene,
  styrene) is exact at the cavity fixed point. Fused and bridged systems are exact with a small determinant per ring system.
- With zero cavity sweeps (closed form per bond) errors are 0.03–2.4 % (worst: butadiene 2.4 %, fulvene 1.6 %); the
  optimised atom-level certificate is 4–17 % off on the same set (41 % for cyclobutadiene, exact only for butadiene)
  and cannot tell C8 from 2×C4.
- BZ is **not** a lower bound. A bound is recovered by using BZ Green's functions as a closed-form certificate Λ
  (no optimisation): rigorous lower bounds within 0.0–0.8 % for aromatic systems, chains and pentalene, 3 % for C8.
- Polarizability: no extra non-local variable is needed for the trend. The N³ law of the uniform chain comes from the
  square-root (metallic) closure at zero sweeps (1–7 % low for N = 6…24 with the homogeneous closure, within 2.3 % with
  the alternation-aware one; N = 4 is 9–18 % off at zero sweeps); the linear law of dimerised chains needs a gap-aware
  closure plus about 4 sweeps (within 1.4 %).
- Novelty is in the combination and use, not the mathematics (section 8).

## 2. Construction

Exact starting point (elementary): Tr|X| = (2/π) ∫₀^∞ dy [ Re log det(iy − X) − N log y ],
E(N_el) = Tr H − μ(N_orb − N_el) − Tr|X| for μ in the gap.

**Cavity messages** on directed bonds, z = iy (t_ij = X_ij, ε_i = X_ii):

    g_{i→j}(z) = 1 / ( z − ε_i − Σ_{k∈∂i, k≠j} t_ik² g_{k→i}(z) )

started from the closed-form homogeneous closure g = [a − sqrt(a² − 4S)]/(2S), a = z − ε_i, S = Σ_{k≠j} t_ik²
(decaying root), then T synchronous sweeps (T = 0 is a closed form; T → ∞ is the fixed point).

**Tree (Bethe) part**, stationary in g at the fixed point:

    F_B(z) = Σ_i log[(z − ε_i − Σ_k t_ik² g_{k→i})/z] − Σ_bonds log(1 − t_ij² g_{i→j} g_{j→i})

**Loop part.** r_{i→j} = t_ij g_{i→j}. For a ring C, the holonomy is w_C = Π_{bonds along C} r (one per orientation).

    F_loop(z) = log det(1 − R(z)),   R_{(i→j),(j→k)} = r_{j→k} [k ≠ i]      (non-backtracking operator)
              = Σ_{rings} [log(1 − w_C→) + log(1 − w_C←)]                    if each ring system has one cycle
    Tr|X|_BZ = (2/π) ∫₀^∞ dy Re[ F_B(iy) + F_loop(iy) ]

- Fused pair of rings (naphthalene, azulene, pentalene): det(1 − R) reduces to a 3×3 determinant
  det(1 − P← S P→ S), P = diag of the three branch products, S = J − 1; for symmetric weights (1 − ab − bc − ca)² − 4a²b²c².
- Several orbitals per atom: g and T become matrices, the ring term is log det(1 − ordered holonomy product).
- Quadrature: y = (s/(1−s))³, Gauss–Legendre in s: 16 nodes give 3–6e-4, 24 nodes ≤ 6e-6 (`t6`).

**Uniform ring, closed form** (y = 2 sinh θ, r = −i e^{−θ}):

    E_ring(N) = −4N/π − (8/π) ∫₀^∞ dθ cosh θ · Re log(1 − (−i)^N e^{−Nθ})

The Hueckel rule is the phase (−i)^N of the holonomy at the Fermi level: N = 4n+2 gives log(1 + e^{−Nθ}) > 0
(stabilising), N = 4n gives log(1 − e^{−Nθ}) < 0 (destabilising), odd N gives ½ log(1 + e^{−2Nθ}).
Equivalent image form: E_ring = −N Σ_w Λ_∞(wN), with Λ_∞(2k) = (4/π)(−1)^{k+1}/(4k² − 1) the certificate matrix |H| of the
infinite chain: the ring correction is the chain's own same-sublattice certificate element wrapped around the ring.

**Closed-form certificate (restores the bound).** For a single ring, all Green's function elements follow from the
messages by a geometric series over windings:

    G_ik = [ P_ik (1 + w/(1−w)) + P'_ik /(1−w') ] G_kk^tree,   G_kk^tree = 1/(z − ε_k − Σ t² g)

(P = product of r along the forward arc, P' along the other arc, w, w' the two orientations). Then

    Λ_ik = (2/π) ∫₀^∞ dy [ δ_ik + y Im G_ik(iy) ]   for i = k, 1-hop and 2-hop pairs
    E ≥ Tr X − G(Λ) + const,   G(Λ) = ½ Tr Λ + Σ_ab |W_ab|²/(λ_a + λ_b)

Any positive definite Λ gives a bound (earlier reports); eigenvalues are floored at 1e-7. Λ is not optimised.

## 3. Proven / derived / observed

Proven or known theorem, and checked numerically:
- det(z − X) = exp(F_B) · z^N · det(1 − R) at the cavity fixed point, any graph, any weights and on-site energies
  (orbit-product theorem for Gaussian models; `t0`: 1e-14 on C6, naphthalene, azulene, fulvene, biphenyl with random weights).
- Matrix-valued single-ring version with det(1 − holonomy) (`t5` B: 2e-15 for d = 2, 3, 4 orbitals; 0.1–0.2 without the loop term).
- Exact on every tree at the fixed point, hence exact in the perfect-pairing limit.
- F_B is stationary in the messages at the fixed point (one-line derivative), so tree-part errors are second order in message error.
- Uniform ring formula: matches −4/sin(π/N) and −4/tan(π/N) to 5 decimals for N = 4…20 (`t5` A).
- G(Λ) is a bound for any Λ ≻ 0 (earlier reports).

Derived here, verified only indirectly: the winding-series formula for G_ik (benzene, C4, biphenyl 90° certificates come out exact).

Only observed: everything in section 4 at finite T, truncated cycle sets, the certificate quality, polarizabilities.

Properties:
- Lower bound: lost for BZ (errors of both signs); kept for the certificate route.
- Smoothness: analytic in H at fixed T for y > 0; a ring's term vanishes continuously as any of its hoppings → 0.
  Not tested by finite differences along a bond-breaking path.
- Size-consistent and additive over disconnected parts.

## 4. Numbers (exact μ mid-gap unless stated)

Energies (`t1`, `t3`, `t5`). "tree" = no loop term; "faces" = product over smallest rings only; "zeta" = det(1 − R).
"cert T0" = closed-form certificate with images, zero sweeps (rigorous lower bound). star* = optimised atom-diagonal certificate.

| system | exact | star* | tree | faces | BZ zeta, converged | BZ zeta, T=0 | BZ zeta, T=2 | cert T0 (bound) |
|---|---|---|---|---|---|---|---|---|
| butadiene | −4.4721 | −4.4721 | −4.4721 | | −4.4721 | −4.3662 | −4.4721 | −4.4871 |
| hexatriene | −6.9879 | −7.2111 | −6.9879 | | −6.9879 | −6.9127 | −6.9879 | −7.0097 |
| benzene | −8.0000 | −8.4853 | −7.6394 | −8.0000 | −8.0000 | −8.0000 | −8.0000 | −8.0000 |
| cyclobutadiene | −4.0000 | −5.6569 | −5.0930 | −4.0000 | −4.0000 | −4.0000 | −4.0000 | −4.0000 |
| C8 ring | −9.6569 | −11.3137 | −10.1859 | −9.6569 | −9.6569 | −9.6569 | −9.6569 | −9.9545 |
| C4 + C4 | −8.0000 | −11.3137 | −10.1859 | −8.0000 | −8.0000 | −8.0000 | −8.0000 | −8.0000 |
| naphthalene | −13.6832 | −14.6810 | −13.2133 | −13.6177 | −13.6832 | −13.6871 | −13.6806 | −13.7073 |
| azulene | −13.3635 | −14.5273 | −13.1941 | −13.2230 | −13.3635 | −13.3403 | −13.3554 | −13.4082 |
| pentalene | −10.4556 | −11.9604 | −10.7234 | −10.5821 | −10.4556 | −10.4361 | −10.4034 | −10.5335 |
| fulvene | −7.4659 | −8.1116 | −7.4560 | −7.4659 | −7.4659 | −7.3437 | −7.3934 | −7.4807 |
| styrene | −10.4243 | −10.8831 | −10.0976 | −10.4243 | −10.4243 | −10.3553 | −10.4652 | −10.4362 |
| biphenyl 0° | −16.3834 | −17.3137 | −15.7395 | −16.3632 | −16.3834 | −16.3509 | −16.3785 | −16.4013 |
| biphenyl 90° | −16.0000 | −16.9706 | −15.2789 | −16.0000 | −16.0000 | −16.0000 | −16.0000 | −16.0000 |
| pyridine (h_N = 0.5) | −8.5493 | −9.0427 | −8.2069 | −8.5493 | −8.5493 | −8.5538 | −8.5542 | −8.5501 |
| pyridine (h_N = 1.5) | −9.9136 | −10.4467 | −9.6411 | −9.9136 | −9.9136 | −9.9380 | −9.9492 | −9.9194 |
| pyrimidine-like (two h = 0.5) | −9.1007 | | −8.7883 | −9.1007 | −9.1007 | −9.1024 | −9.1069 | |

Larger fused systems, converged messages (`t3`):

| system | exact | faces only | all simple cycles | zeta | star* |
|---|---|---|---|---|---|
| anthracene | −19.3137 | −19.2222 | −19.4498 | −19.3137 | −20.7552 |
| phenanthrene | −19.4483 | −19.3436 | −19.5276 | −19.4482 | −20.9533 |
| pyrene | −22.5055 | −22.3749 | −22.6554 | −22.5055 | −24.1955 |
| tetracene | −24.9308 | −24.8220 | −25.1301 | −24.9308 | −26.7631 |
| coronene | −34.5718 | −34.3383 | −34.8304 (cycles ≤ 18) | −34.5718 | −37.5499 |
| biphenylene | −16.5055 | −16.5100 | −16.2528 | −16.5055 | −18.1799 |

Biphenyl twist, E(φ) − E(90°) (`t4`), homogeneous closure:

| φ | exact | T=0 | T=1 | T=2 | T=8 | converged, two hexagon terms only |
|---|---|---|---|---|---|---|
| 60 | −0.0986 | −0.0826 | −0.0997 | −0.0969 | −0.0977 | −0.0910 |
| 30 | −0.2901 | −0.2598 | −0.2910 | −0.2862 | −0.2885 | −0.2733 |
| 0 | −0.3834 | −0.3509 | −0.3840 | −0.3785 | −0.3816 | −0.3632 |

Certificate route: barrier 0.4013 (T0, bound at each angle) vs 0.3834 exact; star* gives 0.343.

Polyenes (`t2`), chains are trees so the fixed point is exact; shown is what fixed depth gives. "hom" = homogeneous
closure, "alt" = closure that also carries the hopping alternation (period 2), local in the potential.

Energy per atom:

| N | exact δ=0 | star* | hom T0 | alt T0 | exact δ=0.1 | star* | hom T0 | alt T0 |
|---|---|---|---|---|---|---|---|---|
| 4 | −1.11803 | −1.11803 | −1.09155 | −1.11803 | −1.18849 | −1.18849 | −1.16617 | −1.18849 |
| 8 | −1.18969 | −1.25000 | −1.18239 | −1.18239 | −1.23948 | −1.29059 | −1.22581 | −1.23912 |
| 12 | −1.21604 | −1.30171 | −1.21268 | −1.21268 | −1.25734 | −1.33135 | −1.24569 | −1.25728 |
| 24 | −1.24383 | −1.35657 | −1.24296 | −1.24296 | −1.27544 | −1.37500 | −1.26557 | −1.27544 |

Polarizability along the chain (site spacing 1, finite field 0.01, fixed μ = 0):

| N | δ=0 exact | hom T0 | hom T4 | alt T0 | N³/12π | δ=0.1 exact | hom T0 | hom T4 | hom T8 | alt T0 | alt T2 | alt T4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2.907 | 2.639 | 2.907 | 2.370 | 1.70 | 2.109 | 1.822 | 2.109 | 2.109 | 1.767 | 2.109 | 2.109 |
| 8 | 18.556 | 17.625 | 18.556 | 18.991 | 13.58 | 9.617 | 11.715 | 9.617 | 9.617 | 7.157 | 9.527 | 9.617 |
| 12 | 57.131 | 55.533 | 56.952 | 58.165 | 45.84 | 22.102 | 39.365 | 20.922 | 22.102 | 13.590 | 22.220 | 22.072 |
| 16 | 128.818 | 126.557 | 128.049 | 130.442 | 108.65 | 38.190 | 94.478 | 36.370 | 38.190 | 20.023 | 37.635 | 38.329 |
| 24 | 412.301 | 408.737 | 410.514 | 415.066 | 366.69 | 76.527 | 325.954 | 94.577 | 73.696 | 32.890 | 68.466 | 76.473 |

δ = 0.2, N = 24: exact 26.771; hom T0 253.5, hom T4 29.28, hom T8 26.67; alt T0 15.39, alt T2 25.50, alt T4 26.65.
The star* polarizability was not reproduced here (my quick minimiser was not accurate enough for second differences).

## 5. What restores the polarizability trend

- Uniform chain: the cavity closure at site i is the semi-infinite chain at the local potential, i.e. a Thomas–Fermi
  response with the exact band compressibility (1/π per site instead of the 1/√2 of the atom-level square root).
  That alone gives α ∝ N³ with the right prefactor; the only global variable is μ.
- Dimerised chain: the response range is the correlation length. A metallic closure keeps α growing as N³ until
  T exceeds it (T = 8 for δ = 0.1). A closure that knows the hopping alternation gives the linear law at once
  and the magnitude after 2–4 sweeps.
- So the minimal variables are local: (ε_i, Σt², and the alternation ratio one bond further out) per directed bond.
  Not tested: rings in a field, charged or asymmetric molecules (μ must then be solved for), Coulomb interaction.

## 6. Cost

Per frequency node (16–24 nodes), Hueckel:
- per directed bond: one complex square root (closure) + T complex divisions;
- per ring of length L: 2L complex multiplications and two logs;
- per fused ring system: one small determinant (3×3 for two fused rings; in general the directed edges of the ring system).
For sp blocks: 4×4 complex inverses per directed bond per sweep and one 4×4 determinant per ring orientation.
No diagonalisation, no self-consistent optimisation, forces by back-propagation through T sweeps.
The certificate route adds one Lyapunov solve with a sparse Λ; here it was done by dense eigendecomposition, so its
local cost is not demonstrated.
This numpy prototype is slower than `eigvalsh` at these sizes (0.5 ms vs 0.01 ms); only the scaling argument is claimed.

## 7. Failures and limits

1. BZ is not a bound, and the loop term is first order in message error. At fixed T the error on ring systems oscillates
   with T instead of decaying monotonically (styrene +0.069, +0.052, −0.041, +0.036 for T = 0…3; pentalene 0.02–0.06 up to T = 6).
2. Truncating to simple cycles is not convergent for fused systems: faces only are off by 0.5–1.2 % (under-bound for
   benzenoids and azulene, over-bound for pentalene), all simple cycles over-bind by 0.1–0.8 %, and biphenylene gets worse with more cycles (−16.510 → −16.253, exact −16.506).
   Bridged rings (biphenyl) also need the composite orbits: two hexagon terms give 95 % of the twist barrier.
   The determinant fixes this but its size grows with the fused system; for graphene-like networks the orbit expansion
   around a degree-3 tree is expected to diverge at low frequency (2 branches × |r| = 1/√2 > 1; argued, not tested).
3. Closure dilemma. The homogeneous closure is robust but metallic. The alternation-aware closure is exact for
   dimerised chains but at branch points with unequal hoppings it reads the inequality as a gap: biphenyl at 30°,
   T = 1/2 gives −0.226/−0.371 against −0.290. A version that also alternates the on-site energy gives erratic
   polarizabilities for the uniform chain in a field (−124 to +92 against 34 at N = 10). No single closure passed everything.
4. Choosing μ by maximising the T = 0 functional (it is not a bound, so this is not justified) degrades odd-ring and
   hetero systems to 1–2 % (fulvene −7.301, pentalene −10.271, pyridine h = 1.5 −9.812); converged messages give exact values.
5. Certificate: C8 −9.9545 vs −9.6569 (3 %), pentalene 0.75 %; the 2-hop pattern is the limit, same as the optimised
   shared-neighbour level of the earlier reports. Antiaromatic Λ is singular and needs the eigenvalue floor.
6. Not tested: real sp σ+π molecules (only the matrix identity on random blocks), non-orthogonal basis, forces,
   finite-difference smoothness, odd rings at open shell, anything beyond 24 atoms.

## 8. Prior art and novelty

- The determinant identity is the orbit-product theorem for Gaussian belief propagation (Johnson, Chernyak, Chertkov,
  ICML 2009, arXiv:0904.3769) and the graph zeta function link (Watanabe and Fukumizu, arXiv:1002.3307).
- Energy from an imaginary-axis integral of the characteristic polynomial is Coulson's formula; the energy effect of a
  cycle as such an integral is Gutman and Bosanac (1977), extended to pairs and triplets of cycles; topological resonance
  energy uses the matching polynomial as acyclic reference. The cycle signs (4n+2 vs 4n) are known from there.
- Tree reference with ring clusters attached is the cluster–Bethe-lattice method (Joannopoulos and Yndurain, 1974);
  square-root terminators are the recursion method and bond-order potentials.
- Not found in six searches: the universal-cover (cavity) reference with holonomy terms used as an interatomic energy
  functional; the Hueckel rule stated as the phase (−i)^N of a Fermi-level holonomy; the image-sum certificate
  Λ = wrapped chain |H| and its use as a non-optimised input to the G(Λ) bound; the Thomas–Fermi reading of the
  terminator as the source of the N³ polarizability law. The searches were short; the chemistry graph-theory literature
  is large and I did not read the 1977 papers.
- Verdict: known mathematics from three fields put together; the two parts most likely to be new are the closed-form
  certificate (bound without optimisation) and the response result. The differences from Gutman–Bosanac are the
  reference (cover tree, computed locally, instead of polynomials of the whole graph and of G − Z) and locality.

Sources: https://arxiv.org/pdf/0904.3769 · https://arxiv.org/pdf/1002.3307 · https://emis.univie.ac.at/journals/BSANU/36/r1.pdf ·
https://pubs.rsc.org/en/content/articlehtml/1979/f2/f29797500799 · https://link.aps.org/doi/10.1103/PhysRevB.11.2957 ·
https://arxiv.org/pdf/1809.07833
