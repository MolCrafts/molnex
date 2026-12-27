# Closed-shell (Pauli) repulsion inside the pinched-trace family — report (2026-12-25)

Scope: paper derivation + numpy checks against exact generalised-eigenvalue tight binding on toy
models (extended-Hückel type, H_ij = K·½(ε_i+ε_j)·S_ij, K = 1.75, exponential Slater–Koster overlaps).
Energies are eV per spin. Nothing was trained; no real molecule or QM data was used.
Scripts: `lib.py` (`E_ppx2` there is the discarded cavity-dressed variant of §5), `s1_closed.py`, `s2_sign.py`, `s3_unified.py` (+ `.out`), all in this directory.

## 0. Headline

1. **The atom-pinched nuclear norm is sign-blind, and that is a bigger problem than the missing overlap.**
   `Tr√(D_i² + Σ h hᵀ)` cannot tell a filled neighbour from an empty one. Two filled levels a, b < 0 coupled
   by h have exact energy a+b; the pinch gives −√(a²+h²) − √(b²+h²), a spurious attraction ≈ −h²/2|a| − h²/2|b|.
   Even with the *exact* Löwdin Hamiltonian as input it cancels about half of the Pauli repulsion
   (He₂: 46–54 % of exact). The rigorous non-orthogonal generalisation of the pinch (fidelity bound, §3.1)
   inherits this and gives net *attraction* between closed shells.
2. **Pauli repulsion needs no new energy term.** It is the occupation-weighted upward shift of the on-site block
   D_i → D̃_i produced by orthogonalisation; for an all-filled system E = Tr S⁻¹K = Σ_i Tr D̃_i exactly.
   Many-body character, anisotropy, charge dependence and Pauli-induced polarisation all follow from D̃_i being
   a 4×4 matrix that then goes through the same energy functional.
3. **Best construction found** (§4): pair-resummed local Löwdin + third-order three-centre terms for D̃, h̃,
   followed by a *pair-exact pinch* (ppx): same square-root form, but each neighbour's contribution W_ij is taken
   from the exact 8×8 pair problem. Exact for every dimer at any filling and any overlap, no spurious
   attraction, equals the old pinch for D = 0 covalent bonds. It is not a bound.
4. **Main failure:** charge transfer from a closed shell into a neighbour's antibonding orbital (He→σ*, lone
   pair→σ*_OH) is a three-centre process that ppx drops; repulsion in the H-bond toy is too large by ×2.4–3.
   The star-cluster ("hub") functional or triplet increments repair it at higher cost; triplet increments
   break π-conjugated systems.

## 1. Exact closed-shell theory (K = H − μS, Σ = S − 1, D = on-site blocks of K)

- All orbitals filled: Ω = Tr(S⁻¹K). Exact atom decomposition (Schur complement, R = all other atoms):
  E_i = Tr{ [S⁻¹]_ii (D_i − s_iR S_RR⁻¹ k_Ri) },  [S⁻¹]_ii = (1 − s_iR S_RR⁻¹ s_Ri)⁻¹.
- Local approximations of S_RR⁻¹:
  - `pair2`: second order, E = Tr K + Σ_ij Tr(s_ij s_ji D_i − s_ij k_ji) — the usual pairwise "S²" model.
  - `star`: S_RR⁻¹→1. T_i = 1 − Σ_j s_ij s_ji, E_i = Tr T_i⁻¹(D_i − Σ_j s_ij k_ji). Exact for dimers.
  - `star+tri`: S_RR⁻¹→2 − S_RR. T_i += Σ_{j≠k} s_ij s_jk s_ki, numerator += Σ_{j≠k} s_ij s_jk k_ki. Exact through third order.
  - `cav+tri`: as star+tri but s_ij g_{j\i} s_ji with cavity g_{j\i} = (1 − Σ_{k≠i} s_jk s_kj)⁻¹ (exact on trees).
- Leading non-additive term (third order): E₃ = Tr(Σ²K_off) − Tr(Σ³D) over triangles;
  for s shells with Wolfsberg–Helmholz hopping E₃ = 6(K−1)ε s₁₂s₂₃s₃₁ < 0 (attractive for a compact triangle).

**Proven**
- (P1) With uniform ε and H_off = KεS_off: E_rep = (K−1)|ε|(Tr S⁻¹ − N) ≥ 0 for K > 1 and any geometry.
- (P2) Tr S⁻¹ − N ≥ Tr Σ² − Tr Σ³ (from 1/(1+x) ≥ 1−x+x²−x³) and Tr S⁻¹ − N ≥ −log det S ≥ 0 (last step is
  Hadamard–Fischer). So log det S is only a weaker lower bound of the repulsion; it does not appear in the T = 0
  energy and gives the wrong 3-body/2-body ratio (−2/3 instead of −1 at leading order). Not recommended.
- (P3) S_RR⁻¹ ⪰ 2 − S_RR ⇒ Tr S⁻¹ ≥ Σ_i Tr(T_i^{star+tri})⁻¹ whenever those blocks are positive definite.
  The plain star is *not* a bound (532 violations in 2878 random S).
Random-matrix check of P2/P3: minimum slack ≥ −7e-15 in 2878 samples.

**Table 1 — closed shells, interaction energy / non-additive 3-body part (s1_closed.out)**

| system (max overlap) | exact | pair2 | star | star+tri | cav+tri |
|---|---|---|---|---|---|
| He₂ r=1.6 (0.12) E_int | 0.5602 | 0.5518 | 0.5602 | 0.5602 | 0.5602 |
| He₃ triangle r=1.2 (0.27) 3-body | −1.561 | 0 | +0.770 | −2.166 | −1.331 |
| He₃ triangle r=1.6 (0.12) 3-body | −0.1651 | 0 | +0.0259 | −0.1884 | −0.1619 |
| He₃ triangle r=2.0 (0.055) 3-body | −0.01660 | 0 | +0.00102 | −0.01756 | −0.01654 |
| He₃ linear r=1.6 3-body | +0.00865 | 0 | +0.00866 | +0.00007 | +0.00873 |
| He₄ tetrahedron r=2.0 3+4-body | −0.0633 | 0 | +0.0041 | −0.0707 | −0.0665 |
| Ne-like sp triangle r=2.2 (0.043) 3-body | −0.0388 | 0 | +0.0035 | −0.0426 | −0.0385 |
| Ne-like sp linear r=1.8 3-body | −0.00208 | 0 | +0.00131 | +0.00024 | −0.00200 |

Size and sign: for the compact triangle the non-additive part is attractive, −5 % of the pair sum at s = 0.055,
−10 % at 0.12, −18 % at 0.27; the analytic third-order value 6(K−1)εs³ is −0.0184 / −0.202 / −2.23 against exact
−0.0166 / −0.165 / −1.56. For the linear s chain it is repulsive and fourth order (the agreement of the plain star
there is a cancellation specific to this toy, where s₁₃ = s₁₂²/3). Pairwise S^α models have none of this.

## 2. Sign-blindness of the pinch, and three repairs (orthogonal X; s2_sign.out)

| two-level (a, b, h) | exact | pinch | signed pinch t=1 | ppx / hub |
|---|---|---|---|---|
| filled–filled (−1, −1, 0.8) | −2.000 | −2.281 | −2.000 | −2.000 |
| filled–filled (−3, −1, 1.5) | −4.000 | −4.578 | −4.500 | −4.000 |
| polar (−1, +1, 0.5) | −1.118 | −1.118 | −1.118 | −1.118 |
| near-covalent (−0.1, −0.1, 1) | −1.100 | −1.105 | −2.000 | −1.100 |
| (−1, +0.3, 0.6) | −1.2346 | −1.2685 | −1.2685 | −1.2346 |

Cause: the pinch uses moments 0–2 of the local spectrum; the neighbour's level D_j first enters the third moment.

- **Signed pinch (rigorous bound, proven).** ‖X‖_* ≤ Σ‖pieces‖_* for any decomposition. Move the same-sign
  inter-atomic hoppings (weight t_ij ∈ [0,1], any choice) into semidefinite pair pieces
  [[|hᵀ|, ∓h],[∓hᵀ, |h|]] whose nuclear norm is a plain trace:
  Ω ≥ ½Tr X − ½Σ_i [Tr Δ_i + Tr√((D_i + Δ_i⁻ − Δ_i⁺)² + Σ_j h^rest h^restᵀ)], Δ_i = Σ_j t_ij |h_ijᵀ|.
  Exact for diagonally dominant closed shells and polar pairs; no violation in 1500 random matrices.
  **Fails in practice:** −8 instead of −4 for ideal methane at t = 1, and with the closed-form gauge it gives
  −0.95 instead of +0.024 for the water H-bond toy, because the gauge cost is first order in the intermolecular
  hopping whenever the same atom also has a bond. Kept only as a proof device.
- **Hub (star cluster).** E_i = Tr_hub min(X_star,i, 0), leaves decoupled. Exact for dimers, stars and any
  closed-shell cluster. Not a bound (hub − exact ∈ [−3.1, +1.0] on random matrices); hub ≥ pinch always (proven,
  operator Jensen). Mean |error| on random matrices 0.22 vs 1.23 for the pinch.
- **Pair-exact pinch (ppx), new here.** E_i = ½Tr D_i − ½Tr√(D_i² + Σ_j W_ij),
  W_ij = ([|X_pair,ij|]_ii)² − D_i², X_pair = [[D_i, h_ij],[h_ji, D_j]].
  Scalar closed form: W_ij = w h², w = 4·max(0, h² − D_iD_j)/((D_i − D_j)² + 4h²) ∈ [0,1].
  Exact for all dimers; W = hhᵀ when D_i = D_j = 0 (old pinch, so methane/perfect pairing stay exact); W = 0 for
  filled–filled. W_ij ⪯ h hᵀ (proven; W_ij ⪰ 0 is not proven), hence ppx ≥ pinch. Not a bound (ppx − exact ∈ [−1.5, +2.9]
  on random matrices, mean |error| 0.18). It has a kink where a pair level crosses μ (det X_pair = 0).

| bonding regime | exact | pinch | hub | ppx | triplet increments |
|---|---|---|---|---|---|
| methane, ε_s=−1, ε_p=+⅓ | −4.159 | −4.288 | −4.114 | −4.076 | −4.050 |
| butadiene π | −2.236 | −2.414 | −2.414 | −2.414 | −1.932 |
| benzene π | −4.000 | −4.243 | −4.243 | −4.243 | −3.000 |

Conjugation overbinding is untouched by hub/ppx; the triplet-increment extension makes it worse.

## 3. Non-orthogonal (H, S)

### 3.1 Rigorous generalisation of the pinch (proven, numerically confirmed, physically useless for repulsion)
Tr|S^{-1/2}KS^{-1/2}| = F(S⁻¹, K S⁻¹ K) (fidelity F(A,B) = Tr√(A^{1/2}BA^{1/2})); fidelity is monotone under
the pinching channel, so
  Ω ≥ ½Tr(S⁻¹K) − ½Σ_i Tr√([S⁻¹]_ii^{1/2} [K S⁻¹ K]_ii [S⁻¹]_ii^{1/2}).
min(exact − bound) = +2.6e-4 over 994 random (H,S). But He₂: −0.053 against exact +0.560; water toy monomer
error −9.7 eV. It needs exact blocks of S⁻¹ and is sign-blind.

### 3.2 Orthogonalisation layer
- Truncated Löwdin series (2nd/3rd order) diverges in practice for bonded overlaps (S ≈ 0.4–0.6): −6.3 eV on two
  toy waters, He–H₂ repulsion with the wrong sign.
- Pinched-resummed Löwdin (S^{-1/2} = a(Σ²) + Σ b(Σ²) with Σ² → its atom blocks): exact for dimers, but ×1.6
  too repulsive for He–H₂ because three-centre terms with one large intramolecular overlap are missing.
- **Two-scale form that works** (`PAt`): strongly bonded overlaps are assumed already absorbed into an orthogonal
  intramolecular model (in the test: exact Löwdin inside each fragment); the remaining small overlaps are treated by
  exact pair Löwdin transforms, added pairwise, plus all three-centre terms of the series through third order:
  D̃_i = D_i + Σ_j([X₂^{ij}]_ii − D_i) + triangles, h̃_ij = [X₂^{ij}]_ij + three-centre.
  Dropping the three-centre terms (`PA`) loses all non-additivity for closed shells and 7–25 % of He–H₂.

### 3.3 Tables vs exact (s3_unified.out). "@Lex" = functional fed the exact Löwdin X (isolates the functional);
"@PAt" = fully local pipeline.

| E_int | exact | fidelity | pinch@Lex | ppx@Lex | hub@Lex | inc2@Lex | ppx@PAt | hub@PAt | inc2@PAt |
|---|---|---|---|---|---|---|---|---|---|
| He₂ r=1.2 | 2.952 | −0.246 | 1.373 | 2.952 | 2.952 | 2.952 | 2.952 | 2.952 | 2.952 |
| He₂ r=2.0 | 0.1117 | −0.0107 | 0.0599 | 0.1117 | 0.1117 | 0.1117 | 0.1117 | 0.1117 | 0.1117 |
| He→H₂ T-shape r=1.4 | 1.0315 | −0.301 | 0.729 | 0.999 | 0.901 | 1.0315† | 1.014 | 0.924 | 1.046 |
| He→H₂ T-shape r=1.8 | 0.2425 | −0.073 | 0.175 | 0.241 | 0.216 | 0.2425† | 0.242 | 0.219 | 0.2435 |
| He→H₂ collinear r=1.4 | 0.379 | −0.241 | 0.212 | 0.597 | 0.482 | 0.379† | 0.684 | 0.541 | 0.384 |
| He→H₂ collinear r=1.8 | 0.0907 | −0.058 | 0.054 | 0.166 | 0.125 | 0.0907† | 0.192 | 0.142 | 0.0910 |
| water toy H-bond R_OO=2.5 | 0.0706 | −0.238 | 0.114 | 0.170 | 0.065 | 0.068 | 0.226 | 0.086 | 0.081 |
| water toy H-bond R_OO=2.8 | 0.0242 | −0.079 | 0.041 | 0.068 | 0.024 | 0.033 | 0.090 | 0.030 | 0.036 |
| water toy O···O contact 2.1 | 0.1287 | −0.056 | 0.078 | 0.134 | 0.133 | 0.129 | 0.134 | 0.133 | 0.129 |
| water toy O···O contact 2.8 | 0.0079 | −0.0036 | 0.0049 | 0.0080 | 0.0079 | 0.0079 | 0.0080 | 0.0079 | 0.0079 |

(†) triplet increments (inc2) are exact by construction for three atoms; the inc2@PAt entries for He–H₂ therefore
measure the error of the local orthogonalisation alone (+0.3 … +1.4 %).
Toy-water monomer absolute error (two monomers): pinch −3.48, ppx −0.21, hub −0.49, triplet increments ≈ 0.

| He₃ non-additive 3-body | exact | pinch@Lex | ppx@Lex, hub@Lex | ppx@PA | ppx@PAt |
|---|---|---|---|---|---|
| triangle r=1.2 | −1.561 | −0.645 | −1.561 | 0 | −0.900 |
| triangle r=1.6 | −0.1651 | −0.0683 | −0.1651 | 0 | −0.1399 |
| triangle r=2.0 | −0.01660 | −0.00655 | −0.01660 | 0 | −0.01564 |
| linear r=1.6 | +0.00865 | −0.00225 | +0.00865 | 0 | +0.01547 |

The pinch gets the linear-chain sign wrong; the third-order local Löwdin overestimates the (fourth-order) linear term ×1.8.

**Coupling to charge / polarisation.** Because repulsion is a shift of D̃_i fed through the functional, it is weighted
by the occupation n_i = ∂E/∂ε_i and the 4×4 shift has s–p elements, so it polarises. Test: collinear He→H₂,
Pauli-induced charge asymmetry n(H far) − n(H near):

| r | exact | hub@Lex | ppx@Lex | pinch@Lex |
|---|---|---|---|---|
| 1.0 | 0.345 | 0.352 | 0.313 | 0.261 |
| 1.4 | 0.0815 | 0.103 | 0.136 | 0.065 |
| 1.8 | 0.0189 | 0.0253 | 0.0367 | 0.0155 |

Right sign and order of magnitude everywhere; ppx overshoots by up to ×1.9 at long range, hub by ×1.3.

## 4. Recommended construction

1. Model variables: orthogonal on-site blocks D_i, hoppings h_ij for bonded neighbours (as now), plus a small
   Slater–Koster overlap s_ij(r) and k_ij(r) for the remaining contacts.
2. Pauli layer: D̃_i = D_i + Σ_j Φ_ij + Σ_{j≠k} Φ_ijk, with Φ_ij the exact pair-Löwdin shift
   (leading order −½(s_ij k_ji + k_ij s_ji) + ⅜{s_ij s_ji, D_i} + ¼ s_ij D_j s_ji) and Φ_ijk the third-order
   three-centre terms; h̃_ij likewise. This replaces "E_exch = K·S^α": the pair limit is the S² law with a
   non-perturbative 1/(1−s²)-type resummation, α is not a free exponent, and the many-body part is fixed by the
   same two radial functions.
3. Energy: E_i = ½Tr D̃_i − ½Tr√(D̃_i² + Σ_j W_ij) with pair-exact W_ij (ppx); hub when closed-shell→antibond
   charge transfer matters.
4. For purely closed-shell contacts the trace formula `cav+tri` of §1 gives the same physics with only 4×4 inverses.

Per-atom cost (n neighbours inside the overlap cutoff, 4 orbitals):
- old pinch: one 4×4 eigendecomposition.
- Pauli layer: one 8×8 eigendecomposition per pair (or a 4×4 SVD of s_ij), plus O(n²) 4×4 products for triangles.
- ppx: one more 8×8 eigendecomposition per pair + one 4×4 per atom.
- hub: one eigendecomposition of size 4(1+n) per atom. Triplet increments: O(n²) 12×12 per atom.
- cav+tri (closed shells only): one 4×4 inverse per directed pair + O(n²) products.

## 5. Failures and open points

- ppx misses closed-shell→σ* charge transfer: collinear He–H₂ +57…+83 % too repulsive, H-bond toy ×2.4–3
  (ppx@Lex), ×3.2–3.7 through the local pipeline. hub: −60 % at 2.2 Å, −8 % at 2.5 Å, −2 % at 2.8 Å for the H-bond, +27…+38 % collinear He–H₂.
- Dressing the neighbour by its own neighbours (two-level cavity) did not fix this and broke π systems (benzene −3.0).
- Triplet increments fix the closed-shell contacts but give benzene −3.0 vs −4.0; no convergent hierarchy for
  delocalised bonds was found.
- The only rigorous lower bounds that survive with overlap (fidelity pinch, signed pinch) are too loose to use;
  the usable functionals (ppx, hub) are two-sided. The variational-bound property of the original pinch is lost.
- Local Löwdin fails for bonded overlaps; the two-scale split assumes a smooth learned separation between
  "already orthogonal" bonded hoppings and explicit small overlaps. That separation was emulated, not derived.
- Not tested: forces/smoothness at the ppx kink, μ determination, real molecules or SAPT exchange energies,
  parameters other than K = 1.75, d orbitals, GPU cost.
- The toy has a strong He→σ* channel; how much of the ppx error survives with realistic parameters is unknown.

## 6. Closest prior art (three quick searches plus background knowledge; not exhaustive)

- Environment-dependent bond integrals and on-site shifts from inverting the overlap matrix with BOP theory
  (Nguyen-Manh, Pettifor, Vitek, PRL 2000) — the Pauli layer of §4 is in this family; its novelty is low.
- Non-orthogonal tight-binding bond model for closed shells where S⁻¹ plays the role of the density matrix and
  the lowest Löwdin term carries many-atom effects (solid argon overlap potential, arXiv cond-mat/0701179);
  overlap repulsion in the s-valent dimer (arXiv 1112.4638).
- First-order exchange with S⁻¹ and its S² truncation (Murrell-type), density-overlap models (Slater-ISA,
  "Beyond Born–Mayer" arXiv 1606.00734, AVDO arXiv 2510.25629): pairwise, empirical prefactor/exponent.
- Hub functional = one-shell divide-and-conquer / recursion-method local DOS; triplet increments = method of increments.
- Not found in these searches: the pair-exact pinch W_ij, the fidelity-pinch bound for the generalised problem,
  the gauge (signed-pinch) bound, or the statement that the atom-pinched nuclear norm cancels half the Pauli repulsion.
  Absence in three searches is weak evidence.
