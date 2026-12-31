# Electrostatic response of the atom-pinched trace functional

Status: theory and small linear-algebra checks only (numpy/scipy, toy tight-binding models). Nothing trained. Prior art is cited from memory; no literature search was run in this pass.

Scripts (all here, each under 5 min): `core.py` (models and functionals), `t1_theorems.py`, `t2_response.py`, `t2b_lone.py`, `t3_solver.py`, `t4_scaling.py`, `t5_gate.py`, `t6_bound.py`; outputs in the matching `.out` files.

## 0. Verdict

- The convexity and variational claims are true, with one condition: the Coulomb form must contain the self-energies (positive definite). With an off-site-only Coulomb matrix the claim is false.
- The claim "hardness and polarisability come from the bonding curvature" is true mathematically and wrong physically. At fixed chemical potential the response is strictly on-site; all inter-atomic charge flow goes through the shared multiplier mu. The functional is therefore a charge-equilibration (EEM/QEq-class) model with a non-quadratic, bonding-derived atomic hardness. It inherits every known QEq failure: cubic polarisability scaling, fractional charge transfer between separated molecules, polarisability growing as R² with separation.
- All four claims of the external review, (a) to (d), are confirmed numerically.
- A fix was found and tested: replace the shared mu by one multiplier per bond ("bond-resolved pinch"). It keeps concavity in the potentials and exact charge conservation, needs no fragment definition, and is exact for charge flow in the perfect-pairing limit. It restores linear scaling and zero charge transfer at separation. It fails for conjugated chains (under-polarises by 10x), is no longer a lower bound, and the lone-pair treatment is unresolved.

## 1. Theorems

Notation: per spin, Omega_i(D_i) = ½ Tr D_i − ½ Tr sqrt(D_i² + W_i), W_i = Σ_j h_ij h_ijᵀ, D_i = eps_i + V_i − mu. V_i is any symmetric on-site potential matrix (scalar potential, or s-p dipole coupling to a field).

**T1 (joint concavity; true).** Tr sqrt(D_i² + W_i) is the nuclear norm of the row block A_i = [D_i, h_i1, h_i2, …], which is affine in (eps, V, h, mu). Nuclear norms are convex, so Omega_loc is jointly concave in all of them, including matrix-valued potentials. F_N = max_mu [Omega_loc + mu N] is a partial maximum of a jointly concave function, hence concave in (eps, V, h). Check: 300 random midpoint tests with 4x4 matrix blocks, no violation; F_loc ≤ E_exact in all.

**T2 (bounded populations, exact charge conservation; true).** P_i = ∂Omega_i/∂D_i = ½[1 − sym(S_i⁻¹ D_i)], S_i = sqrt(D_i² + W_i). S_i⁻¹ D_i is a sub-block of the partial isometry S_i⁻¹ A_i, so it is a contraction and 0 ⪯ P_i ⪯ 1. Stationarity in mu gives Σ_i Tr P_i = N exactly. Check: eigenvalues in [0.009, 0.994], N error 1e-14.

**T3 (Legendre dual; true).** T(n) = max_V [F_N(V) − V·n] is convex with domain inside the bounded population set and Σn = N. One orbital: f_i(n) = −sqrt(w_i) sqrt(n(1−n)), hardness sqrt(w_i) / (4[n(1−n)]^1.5), equal to 2 sqrt(w_i) at half filling (review claim (a), confirmed to 6 digits). This is the non-interacting kinetic functional of the Hubbard dimer applied per atom with effective hopping sqrt(w_i). Matrix case: T_i(P) = −Tr sqrt(R W_i R), R = sqrt(P(1−P)), exact when [D_i, W_i] = 0 (error 1e-14) and otherwise only an upper bound of the true dual (200 random cases, true value lower by up to 0.19).

**T4 (self-consistency; true only with a positive Coulomb form).** With E_C = ½ dnᵀ J dn and J ≻ 0:

  E_tot = min_n [T(n) + v_ext·n + ½ dnᵀJ dn] = max_{v,mu} [2 Σ_i Omega_i(eps_i + v_i − mu) + mu N − (v − v_ext)·n0 − ½ (v − v_ext)ᵀ J⁻¹ (v − v_ext)].

The right-hand side is an unconstrained strictly concave problem in the potentials, so the solution is unique. The same proof holds for multipoles if (charge, dipole) are linear functionals of P_i and the multipole interaction matrix is positive definite. Check (water-like): six random starts reach the same maximum to 1e-8 eV; v* = J dn to 5e-6.

Counterexample without self-energy (review claim (b), confirmed): two equivalent one-orbital sites, J = [[0,k],[k,0]]. E(x) = −2b sqrt(¼ − x²) − k x² disproportionates for k > 2b (k = 2.1b gives |x| = 0.15; k = 4b gives 0.43). With self-energy U ≥ k it stays symmetric. Since hopping decays exponentially and Coulomb as 1/r, the point-charge version always fails at some distance.

**T5 (envelope theorem; true).** E_tot is a maximum over (v, mu), so dE/dR is the partial derivative at fixed (v*, mu*), including the −½ vᵀ(∂J⁻¹/∂R)v term. Check: total 47.009011 eV/Å, partial 47.009011. With v wrong by 0.05 eV the energy error is 1e-3 eV (second order) but the frozen-v force error is 9e-3 eV/Å (first order). Forces from an unconverged solve must be differentiated through the solver.

**T6 (charges are consistent; true).** dE_tot/dv_ext,i equals the population used in the Coulomb term (water-like: 5.983429, 1.008285, 1.008285 both ways). Total charge error 4e-16.

**T7 (response structure; new, negative).** At fixed mu, M_i = D_i² + W_i does not depend on any other atom's potential, so ∂P_i/∂V_k = 0 for k ≠ i. For one orbital: chi = −C + C 1 1ᵀ C / (1ᵀC1), C = diag(w_i / (2 s_i³)) per spin. That is EEM/QEq with hardness 1/c_i. The functional has finite compressibility dN/dmu = Σ c_i where an insulator has zero; this is the missing chemical-potential plateau.

**T8 (over-softness; new).** F_loc ≤ E_exact for all potentials. Where they touch, the Hessian of the difference is positive semidefinite, so the local functional is at least as polarisable as exact tight binding at every point where its energy is exact. Check (methane-like perfect pairing, energies equal to 1e-5): charge-flow polarisability exact 0.13201, pinch 0.26402, exactly a factor 2.

**T9 (size consistency; refuted for shared mu).** For non-interacting fragments, shared-mu F equals the minimum over fractional partitions of Σ F_A(N_A), and F_A(N) is smooth and strictly convex (dimer: −b sqrt(N(2−N)) against the exact piecewise-linear form). Fractional transfer occurs whenever fragment chemical potentials differ. Review claim (c) confirmed: x = −d / sqrt((b_A+b_B)² + d²) reproduced to 6 digits, exact gives 0. Review claim (d) confirmed: without hopping mu is non-unique on an interval (energy and populations stay unique); with hopping t the curvature is −t²/(1+t²)^1.5, so mu is unique but ill-conditioned as t → 0.

## 2. Numbers against exact tight binding

Toy sp models (Harrison-type parameters, on-site s-p dipole 0.45 Å), polarisability in Å³. "scc" = Gaussian-charge monopole Coulomb with self-energy, applied identically to all functionals.

| System | Quantity | Exact | Pinch, shared mu | Bond-resolved |
|---|---|---|---|---|
| HF-like, scc | q(F) / alpha_zz | −0.136 / 0.233 | −0.072 / 0.474 | same as pinch |
| Water-like, scc | q(O) / alpha_iso | −0.127 / 0.222 | +0.017 / 0.517 | +0.017 / 0.496 |
| Ethylene-like, scc | q(C) / alpha (xx, yy, zz) | −0.021 / 0.65, 0.43, 2.69 | +0.127 / 3.03, 1.76, 5.38 | −0.008 / 0.80, 1.83, 2.72 |
| Propane-like, scc | q(C) / alpha_iso | 0.072, 0.016 / 1.157 | 0.086, 0.052 / 6.475 | 0.071, 0.013 / 1.344 |

- The pinch gets the sign of the oxygen charge wrong in the water-like model and over-polarises by 2x to 6x.
- Water-like decomposition (bare): charge flow alone, exact 0.465 / 0.277 (xx / zz) against pinch 0.868 / 0.319; on-site s-p alone, exact 0.169 / 0.089 / 0.069 against pinch 0.256 / 0.073 / 0.206. On-site polarisation is also too soft, by up to 3x.
- Saturation exists: HF-like alpha_zz falls from 0.474 to 0.398 between 0.01 and 5 V/Å (exact 0.233 to 0.200).

Length scaling, alkanes C_nH_2n+2, bare alpha along the chain:

| n | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Exact | 0.465 | 0.902 | 1.351 | 1.820 | 2.738 | 3.657 |
| Pinch, shared mu | 1.895 | 9.705 | 28.21 | 61.87 | 192.8 | 438.6 |
| Bond-resolved | 0.535 | 1.029 | 1.524 | 2.020 | 3.012 | 4.003 |

Dimerised one-orbital chain (conjugated model), scc alpha_zz:

| n | 2 | 4 | 8 | 12 | 16 | 24 | exponent |
|---|---|---|---|---|---|---|---|
| Exact | 3.25 | 12.27 | 48.93 | 111.4 | 198.1 | 430.2 | 1.9 |
| Pinch, shared mu | 3.25 | 16.59 | 75.27 | 190.2 | 374.6 | 1000.7 | 2.4 (bare: 2.94) |
| Bond-resolved | 3.25 | 5.82 | 12.75 | 19.87 | 27.04 | 41.47 | 1.05 |
| Gated, kappa fitted at n=12 | 3.25 | 14.23 | 53.31 | 111.4 | 182.6 | 347.0 | — |

Two separated molecules (water-like + HF-like, no hopping between them, scc):

| R (Å) | Net charge on water: exact / pinch shared / per-fragment mu / bond | alpha along R: exact / pinch shared / per-fragment / bond |
|---|---|---|
| 4 | 0 / +0.058 / 0 / 0 | 0.411 / 9.04 / 0.988 / 0.988 |
| 20 | 0 / +0.048 / 0 / 0 | 0.409 / 162.4 / 0.984 / 0.984 |
| 200 | 0 / +0.046 / 0 / 0 | 0.409 / 15349 / 0.984 / 0.984 |

Without Coulomb the spurious transfer is 0.155 e. The self-energy reduces it to 0.046 e but does not remove it, and the R² growth remains. The review's Test 1 with Coulomb gives the same picture: alpha 34 → 5260 Å³ from R = 5 to 80 Å against exact 7.3 → 6.9, while the constrained Hessian stays positive (3.8 to 4.1 eV). So the problem is not instability; it is a stable, wrong, metallic answer.

## 3. Fix: bond-resolved pinch

Construction. Each atom i gets channels c = its bonds, with positive weights Pi_ic = (W_i + eta²)^-½ h_ij h_ijᵀ (W_i + eta²)^-½ plus a share of the non-bonding remainder eta²(W_i + eta²)⁻¹, so that Σ_c Pi_ic = 1. Each bond b carries one multiplier lambda_b:

  Omega_i = ½ Σ_c Tr(Pi_ic D_ic) − ½ Tr sqrt(W_i + Σ_c D_ic Pi_ic D_ic), D_ic = eps_i + V_i − lambda_c,
  E = 2 max_lambda [Σ_i Omega_i + Σ_b lambda_b nu_b], nu_b = Σ_ends (n0_i / 2) Tr Pi_ic / d_i.

Properties (proved or checked):
- All lambda equal reproduces the shared-mu pinch exactly, so E_bond ≥ E_pinch.
- Still a nuclear norm of an affine matrix: concave in (V, lambda). T4, T5, T6 carry over, total charge is conserved because Σ_b nu_b = N/2.
- One-orbital dual: f_i = −½ sqrt(w_i) sqrt(1 − 4 Σ_j p_ij² / omega_ij) with antisymmetric bond transfers p_ij and omega_ij = h_ij²/w_i. The pinch has (Σ_j p_ij)² in the same place. By Cauchy–Schwarz the new form is larger: charge passing through an atom now costs energy. This is a split-charge model whose bond stiffness is derived, saturating, and vanishes with the bond.
- Weights go to zero with h_ij, so separated fragments get integer charges continuously, with no fragment bookkeeping.
- Charge-flow response is exact in the perfect-pairing limit (methane-like: 0.13201 against 0.13201).

Failures of the fix:
- Conjugated systems: it removes delocalised response (41 against 430 Å³ at n = 24). A concave tie −½ kappa_i (lambda_b − lambda_b')² between bonds meeting at an atom interpolates to the pinch (kappa → ∞ recovers it to 1e-5). One kappa fitted at n = 12 holds to about 20% over n = 4…24, but does not transfer to a heteropolar chain (205 against 96). kappa must depend on the local gap; no formula yet.
- Not a lower bound: above exact in 19 of 200 random heteropolar graphs, worst +3.6 eV.
- Lone pairs. Sharing lone-pair weight among bonds reduces to the pinch for HF and water (alpha 2x too large). A separate lone-pair channel over-corrects: HF alpha_zz 0.076 against 0.233, q(F) −0.199 against −0.136, energy 0.9 eV above exact. Water: alpha_iso 0.129 against 0.222, energy +0.08 eV. The truth is bracketed; neither variant is right. The channel is defined by hopping direction, while real s-p hybridisation is set by on-site energies.
- On-site polarisation is unchanged and still too soft (ethylene out-of-plane 1.83 against 0.43).
- The second-order block-pair correction from the notes does not help: compressibility drops 5x but scaling stays cubic (exponent 2.94).

## 4. Recommended solver

- Solve the dual in the potentials. Each Newton step is one linear solve of charge-equilibration form (hardness + J with a charge constraint); for the pinch the hardness is atom-block-diagonal plus rank one, for the bond-resolved version it is a sparse bond Laplacian.
- Measured from a zero start: charge error after 1 / 2 Newton steps is 4e-7 / 6e-15 (water-like), 6e-6 / 5e-14 (propane-like), 3e-3 / 1e-6 (heteropolar chain, |dn| = 0.28). Energy error after one step ≤ 2e-5 eV for the molecules, 4e-3 eV for the chain.
- Recommendation: two Newton steps with the response recomputed, differentiated through. One step is second-order perturbation theory; what it loses is saturation and it fails for strongly polar or near-metallic cases.
- Plain fixed-point iteration is not usable: rho(chi J) is 1.35 (ethylene), 2.1 (propane), 5.3 (chain) for the pinch, so it diverges without damping; mixing 0.2 needs 30 steps for 1e-4.
- The bond-resolved version is better conditioned (rho 0.2 to 0.6) but adds an inner concave maximisation over bond multipliers; a joint Newton over (v, lambda) is the natural form, not yet implemented.

## 5. Failure modes, summarised

| Failure | Shared-mu pinch | Per-fragment mu | Bond-resolved |
|---|---|---|---|
| Over-polarisation in molecules | 2x to 10x | same inside a molecule | about +10 to 25% for alkanes; lone pairs open |
| Length scaling, saturated chain | cubic | cubic | linear, +10% |
| Conjugated chain | 2.3x too large at n = 24 | same | 10x too small |
| Fractional charge at separation | 0.05 e with self-energy, 0.16 without | none, but needs discrete fragments | none, continuous |
| Point-charge Coulomb | unstable for k > 2b | same | same; use finite densities |
| Gapless / plateau | no plateau anywhere | none inside a fragment | plateau per bond |
| Lower bound | kept | kept | lost |
| Heteronuclear dissociation | ionic limit as in exact tight binding; needs an on-site U beyond this scope | same | same |

## 6. Prior art and what differs (from memory, not re-searched)

- EEM / QEq (Mortier; Rappé and Goddard): same response structure as T7. Difference: hardness here is derived from hopping, non-quadratic, and bounds the populations.
- QEq polarisability and dissociation failures (Warren, Davis, Patel; Chen and Martínez, QTPIE): the failures in section 2 are those.
- Split-charge equilibration (Nistor, Polihronov, Müser, Mosey), AACT (Chelli et al.), bond-capacity model (Poier and Jensen): the bond-resolved pinch is of this class. Difference: bond stiffness is not a fitted parameter but the dual of a matrix square root, with saturation and automatic decay at dissociation. The gated family corresponds to mixing split-charge and atomic terms.
- ACKS2 (Verstraelen et al.): also uses the potential as a variable with a non-interacting response kernel; there the kernel is a fitted linear-response matrix, here it is the Hessian of a closed-form nonlinear functional.
- SCC-DFTB (Elstner et al.): same second-order Coulomb term; the band energy there needs diagonalisation, and has the correct plateau.
- Hubbard-dimer site-occupation functional (Carrascal, Ferrer, Smith, Burke): T3's one-orbital dual is that functional.

## 7. Open

1. A local formula for the through-atom tie kappa_i (it should scale as hopping²/gap³).
2. A channel definition that handles lone pairs and s-p hybridisation by energetics, not hopping direction.
3. On-site polarisation is too soft in every variant.
4. Whether a rigorous lower bound can be kept: the convex route is to add symmetric-bond-order and pair N-representability constraints, which costs an inner optimisation per bond.
