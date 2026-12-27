# Can the sparse Lyapunov certificate be predicted? — numerical test (2026-12-26)

numpy only, no networks, no GPU, every script < 2 min single-threaded. Directory: `swarm/predict/`
(`plib.py`, `s0_check.py` … `s5_cost.py`, outputs in `*.out`).

## Verdict

**Not viable as posed** (simple local predictor, evaluate G once, cost of one small eigendecomposition per atom).
**Conditionally viable only as "flexible learned warm start + 1 polishing step"**, and then it is a linear-scaling
solver with a learned initial guess, not a closed-form potential. Three independent reasons:

1. The target is ill-posed without a gauge. The optimum of G is a flat face (exactly so for the unrestricted problem),
   and for the bond pattern the un-gauged optimum lies **on the boundary of the positive-definite cone** in most
   molecules, where the curvature of G diverges. "Any Lam is a bound, error second order" is true but the
   second-order constant is unbounded there, and a small error makes Lam indefinite (bound undefined).
2. With a gauge (log-det, tau = 1e-2 eV) the map geometry → Lam is unique, smooth and learnable, but it needs about
   1 % accuracy, a 2–3 bond receptive field and a nonlinear regressor. Equivariant least squares on local
   second-moment-type descriptors reaches only 8–20 % (12–100 kcal/mol loose, relative-energy scatter 6–60 kcal/mol).
3. At the bond level G(Lam) is not a closed form: Lam is not block diagonal, so one evaluation needs a Lyapunov
   solve. Measured: 5–6 preconditioned CG iterations, about 45–60 small-eig equivalents per atom, against 0.7 for
   the atom-only closed form.

What does work: one molecule, full or 2–3-bond geometric input, kernel ridge regression with ~1000 samples gives
0.5–1.5 % in Lam and 0.05–0.5 kcal/mol; one Newton step after that gives < 0.1 kcal/mol. Transfer between molecules
with such a flexible predictor was not tested (it would need a network).

## Setup

- Toy orthogonal sp tight binding as in `geom/spmodel.py`, plus Harrison (r0/r)² distance scaling and an O atom
  (es −29, ep −14). At reference bond lengths ethylene is identical to the earlier toy (twist per spin
  0.1535 / 0.5962 eV exact; bond pattern here 0.1536 / 0.5965). Butadiene differs slightly from the earlier toy
  (central bond hopping now scaled by distance).
- Fixed mu = −9.0 eV, checked to lie in the gap for every geometry used (geometries where it does not are rejected;
  ethylene twist is limited to ≤ 80° for this reason; 80–90° is done separately with mid-gap mu).
- Energies are for both spins, kcal/mol unless stated. "Looseness" = E(Lam_opt) − E(Lam) ≥ 0: how far below the
  optimal bound a given Lam lands.
- Lam is optimised directly as a sparse symmetric matrix (atom blocks + bonded-pair blocks) by Newton's method
  with exact Hessian (finite-difference check 3e-9).
- Gauge: Lam_tau = argmin G(Lam) − tau·log det Lam (central path). tau = 1e-2 eV is the default; 1e-3 also reported.

## 1. Uniqueness, gauge, smoothness, invariants (`s0_check`, `s1_smooth`)

**Not unique without a gauge.**
- Unrestricted problem: Lam = |X| + Z with any Z that anticommutes with sign(X) gives G = Tr|X| exactly
  (checked to 1e-14 for |Z| up to 1.4 eV). The flat family has n_occ·n_virt dimensions (36 of 78 for ethylene).
- Bond pattern: as tau → 0 the smallest eigenvalue of Lam goes to zero and the largest Hessian eigenvalue diverges:

| molecule | lam_min (eV) at tau = 1e-2 / 1e-3 / 1e-4 / 1e-5 | max curvature (1/eV) |
|---|---|---|
| ethylene | 1.56 / 0.58 / 0.11 / 0.014 | 1 / 2 / 7 / 47 |
| butadiene | 0.12 / 0.013 / 0.0013 / 0.0001 | 7 / 65 / 640 / 6400 |
| propene | 0.77 / 0.35 / 0.047 / 0.004 | 2 / 3 / 21 / 200 |
| alkane C6 | 1.27 / 0.13 / 0.016 / 0.001 | 0.8 / 5 / 43 / 330 |
| methanol | 1.20 / 0.51 / 0.34 / 0.32 | 1 / 2 / 3 / 3 (interior optimum) |
| formaldehyde | 0.65 / 0.64 / 0.64 / 0.64 | 2 (interior optimum) |

  Same behaviour at mu = −9.3, so it is not an artefact of mu = e_p.

**Cost of the gauge** (E_bond − E_exact, eV): ethylene −0.020 / −0.002 (tau 1e-2 / 1e-3), butadiene −0.103 / −0.044
(limit −0.039), propene −0.042 / −0.006, alkane C6 −0.226 / −0.136 (limit −0.127), polyene C8 −0.89 / −0.80 (limit −0.79;
the bond pattern itself is 18 kcal/mol loose for this conjugated chain). Bias on relative energies along all scans:
≤ 0.29 kcal/mol at tau = 1e-2, ≤ 0.05 at 1e-3.

**With the gauge: unique and smooth.** Hessian positive definite everywhere. Nine scans, step 1–5° or 0.01 Å:

| scan | max \|dLam\|/\|Lam\| per step | remark |
|---|---|---|
| ethylene twist −20…75° (through planar) | 0.9 % per degree | no kink at 0° |
| ethylene C=C 1.20…1.60 Å, HCH 100…130°, one C–H 0.95…1.30 Å | 0.6–1.2 % per 0.01 Å or degree | |
| butadiene torsion 0…180°, propene twist and methyl rotation, formaldehyde wag, methanol OH torsion | 0.3–0.8 % per degree | |
| ethylene 60→89.99°, mid-gap mu (gap 1.47 → 0.0005 eV) | 0.8–2.2 % per degree (tau 1e-2), up to 2.9 % (1e-3) | continuous; lam_min → 0.020 (0.002); curvature → 48 (500) |

Second differences are 10–100 times smaller than first differences in all scans. Gap closing does not produce a jump, but
the certificate approaches the cone boundary and the looseness of the gauged bound grows to 0.025 eV (tau 1e-2).

**Covariant content** (ethylene, tau 1e-3, bond frame, eV). Atom block: s–s 18.8, s–p vector along C=C −3.3, p–p
tensor with three different principal values 14.0 / 1.55 / 9.9. C–C pair block: five two-centre invariants
(ss 3.08, s–pσ ∓1.60, ppσ 0.32, ppπ −0.30) plus a π anisotropy of the same size as ppπ itself (−0.30) and, when
twisted, further non-two-centre terms up to 0.6 eV. The non-Slater–Koster part is 11–17 % of the pair-block norm at
clean geometries and 18 % on average (max 29 %) in a thermal ensemble.

**How many components vary** (PCA over 300 thermal + twisted ethylene geometries, blocks in local frames; number of
principal components for 99 / 99.9 / 99.99 % of variance):

| block | Lam_opt (tau 1e-2) | Lam_opt (tau 1e-3) | exact \|X\| block |
|---|---|---|---|
| C atom (10 entries) | 7 / 9 / 10 | 6 / 9 / 10 | 7 / 8 / 10 |
| C–C pair (16 entries) | 10 / 15 / 16 | 11 / 15 / 16 | 8 / 14 / 16 |
| C–H pair (4 entries) | 4 / 4 / 4 | 3 / 4 / 4 | 3 / 4 / 4 |

All symmetry-allowed components vary. There is no hidden low-dimensional structure; the object is as rich as a block of
the density matrix, and its thermal variation is larger (atom block rms 2.8–3.3 eV against 1.7 eV for |X|).

## 2. Sensitivity (`s2_sens`)

Mean energy error (kcal/mol) for independent relative Gaussian errors on every stored element, 40 draws;
in brackets the fraction of draws where Lam stops being positive definite.

| molecule | tau | 1 % | 3 % | 10 % | 30 % |
|---|---|---|---|---|---|
| ethylene | 1e-2 | 0.14 | 1.0 | 13 | 163 (18 %) |
| butadiene | 1e-2 | 0.26 | 2.4 | 27 | 1300 (68 %) |
| propene | 1e-2 | 0.22 | 2.1 | 26 | 264 (70 %) |
| formaldehyde | 1e-2 | 0.09 | 0.85 | 9.9 | 171 (18 %) |
| methanol | 1e-2 | 0.16 | 1.4 | 18 | 233 (57 %) |
| ethylene | 1e-3 | 0.24 | 2.6 | 54 (12 %) | 223 (78 %) |
| butadiene | 1e-3 | 0.69 | 7.1 (5 %) | 79 (65 %) | (97 %) |
| butadiene | 1e-4 | 2.6 (10 %) | 42 (57 %) | (100 %) | (100 %) |

- Quadratic up to about 10 %: error ≈ c·eps² with c ≈ 1000–2900 kcal/mol at tau 1e-2, i.e. roughly 0.5–0.7 kcal/mol
  per heavy atom at 3 %. It is extensive.
- Barrier error with independent errors at the two end points (rms): ethylene 0→60° 0.09 / 0.9 / 21 kcal/mol at
  1 / 3 / 10 %; butadiene 180→90° 0.13 / 1.0 / 25 (exact barriers 27.5 and 5.8).
- Coherent errors cancel: the same uniform scale error at both end points gives 0.01 kcal/mol at 3 % and 0.13 at 10 %.
  Scaling only the pair blocks does not cancel as well: 0.06–0.16 at 3 %, 0.8–2.6 at 10 %.
- Which components matter (3 % error on one type only, tau 1e-2, kcal/mol): atom p–p 0.3–1.1, atom s–s 0.3–0.8,
  C–H pair 0.05–0.5, atom s–p 0.003–0.18, each C–C pair sector ≤ 0.05. About 13–16 Hessian eigenvalues per
  molecule are below 1e-3 /eV (nearly free directions), the median is 0.1–0.2 /eV.

Answer: 3–10 % is not enough. 3 % uncorrelated error gives 1–2.5 kcal/mol per small molecule and grows with size;
10 % gives 10–35 kcal/mol and occasional loss of positive definiteness. About 1 % is needed for < 1 kcal/mol in
relative energies of 2–4 heavy-atom molecules, unless the errors are smooth in geometry.

## 3. Locality (`s3_local`, `s4c_recfield`)

Relative change of heavy-atom blocks k bonds from a perturbed bond (tau 1e-2), optimal sparse Lam against the
exact |X| block:

| perturbation | k=0 | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| polyene C8, terminal CH2 twisted 30°: Lam atom block | 0.40 | 0.058 | 0.034 | 0.013 | 0.0076 |
| same, \|X\| atom block | 0.26 | 0.0082 | 0.0023 | 0.0007 | 0.0002 |
| alkane C8, terminal C–C +0.1 Å: Lam atom block | 0.058 | 0.026 | 0.016 | 0.0068 | 0.0052 |
| same, \|X\| atom block | 0.046 | 0.0003 | 0.0001 | 5e-6 | 1e-6 |

The optimal sparse certificate is much less local than the density matrix: it decays by a factor of about 1.5–2 per
bond, against about 10 per bond for |X| in the alkane.

Energy error (kcal/mol) if only blocks within k bonds of the change are updated:

| perturbation | k=0 | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| polyene, CH2 twist 30° (dE 5.7) | 6.0 | 1.0 | 0.29 | 0.05 | 0.07 |
| polyene, C=C +0.1 Å | 1.15 | 0.34 | 0.08 | 0.08 | 0.01 |
| alkane, C–C +0.1 Å | 0.65 | 0.19 | 0.02 | 0.03 | 0.001 |
| alkane, one H moved 0.15 Å | 0.18 | 0.03 | 0.003 | 0.000 | 0.001 |
| polyene, CH2 twist, tau 1e-3 | not PD | 4.2 | 0.33 | 0.06 | 0.06 |

Flexible regressor with a restricted input (butadiene, thermal jitter 0.05 Å, cubic-kernel ridge regression per
block on the Cartesians of atoms within k bonds, 1000 train / 250 test, tau 1e-2):

| receptive field | error in Lam | looseness mean ± std | not PD | after 1 Newton step |
|---|---|---|---|---|
| k = 0 | 11.3 % | 226 ± 2980 | 2 / 250 | 174 ± 2380 |
| k = 1 | 4.3 % | 3.8 ± 3.9 | 3 / 250 | 0.30 ± 1.17 |
| k = 2 | 1.5 % | 0.51 ± 0.40 | 0 / 250 | −0.05 ± 0.04 |
| k = 3 | 0.74 % | 0.14 ± 0.13 | 1 / 250 | −0.04 ± 0.03 |
| all atoms | 0.65 % | 0.13 ± 0.12 | 1 / 250 | −0.05 ± 0.04 |

(negative values: one Newton step on the gauged objective lands slightly below the gauged optimum in G.) With tau = 1e-3
the same test gives 53–93 of 250 predictions that are not positive definite even at 0.8 % error.

Receptive field needed: 2 bonds for about 0.5 kcal/mol, 3 bonds for about 0.1 kcal/mol, for a single local change;
conjugated chains are the slow case.

## 4. Amortisation without a network (`s4_amort`, `s4b_fullinfo`)

**(a) Equivariant least squares on local descriptors.** Lam block = sum of coefficients times O(3)-equivariant
matrix words built from the local blocks of X: D_i, second moment S_i = Σ_j X_ij X_ji, A_i = sqrt(D_i² + S_i),
A_i⁻¹, Σ_j X_ij A_j⁻¹ X_ji, third- and fourth-moment pieces; for pair blocks X_ij dressed on either side by these and by
Sylvester solves with (A_i, A_j). Separate coefficients for s–s, s–p, p–p trace / traceless / antisymmetric sectors
and per element or pair type. "Linear" = 54 (atom) / 78 (pair) columns, "quadratic" = 138 / 264. Trained on 320 thermal
geometries of ethylene, propene and methanol (jitter 0.05 Å, random torsions). 40 held-out geometries per molecule,
tau 1e-2, kcal/mol, mean ± std (std is the relative-energy error inside one molecule):

| molecule | seen | Lam error | predicted Lam only | +1 Newton | +2 Newton | +2 cheap local steps | closed-form atom Lam | atom Lam + 4 Newton |
|---|---|---|---|---|---|---|---|---|
| ethylene | yes | 8.0 % | 11.6 ± 9.5 | 3.4 ± 5.4 | 0.8 ± 2.5 | 0.4 ± 0.5 | 174 ± 9 | 0.7 ± 2.7 |
| propene | yes | 15.9 % | 22.7 ± 13.2 | 9.3 ± 4.0 | 3.0 ± 2.5 | 2.6 ± 1.2 | 247 ± 6 | 2.1 ± 6.3 |
| methanol | yes | 18.1 % | 59 ± 66 | 26 ± 42 | 10.6 ± 24 | 2.9 ± 6.6 | 226 ± 6 | 7.5 ± 9.7 |
| butadiene | no | 21.5 % | 64 ± 13 | 36 ± 12 | 15.3 ± 7.6 | 10.2 ± 11.3 | 299 ± 7 | 1.7 ± 5.4 |
| formaldehyde | no | 44 % | 81 ± 11 | 51 ± 20 | 19.9 ± 14.6 | 3.3 ± 2.9 | 144 ± 4 | 4.9 ± 5.5 |

(linear basis; the quadratic basis is within noise of it: 7.5–18 % seen, 20–53 % unseen.)

- The fit residual on the training set itself is 12–26 % of the rms block entry for C, H, C–C and C–H blocks. This is
  under-fitting: the map is not a low-order polynomial in these moments, and more columns do not help.
- Adding butadiene and formaldehyde to the training set brings them to 49 ± 11 and 38 ± 6 (predict only),
  4.7 ± 1.9 and 1.2 ± 2.6 after two cheap steps. Still above 1 kcal/mol.
- With tau = 1e-3 everything is worse: 25–275 kcal/mol predicted-only, 5–30 after two cheap steps, and the
  positive-definiteness fallback is used in 5–100 % of the geometries.
- The predicted Lam is always much better than the closed-form atom-level Lam (144–299 kcal/mol loose), and it saves
  about two Newton iterations out of four to six. It never reaches 1 kcal/mol by itself.

Scans, relative energies in kcal/mol (linear basis, three training molecules, tau 1e-2):

| scan | exact | optimal bond pattern | predicted | +1 Newton | +2 Newton | +2 cheap | closed-form atom | optimal atom pattern |
|---|---|---|---|---|---|---|---|---|
| ethylene twist 30 / 60 / 75° | 7.1 / 27.5 / 42.0 | 7.1 / 27.7 / 42.3 | 7.3 / 22.8 / 28.5 | 7.2 / 25.6 / 36.2 | 7.2 / 27.6 / 40.5 | 7.2 / 27.7 / 40.8 | 4.8 / 14.3 / 17.8 | 8.2 / 30.2 / 39.4 |
| butadiene 135 / 90 / 45° (unseen) | 2.8 / 5.8 / 2.8 | 3.0 / 6.0 / 3.0 | 2.2 / 4.5 / 2.3 | −4.1 / −1.5 / −4.1 | 5.6 / 8.2 / 5.4 | 2.8 / 5.7 / 2.8 | 4.5 / 9.0 / 4.5 | 1.5 / 2.7 / 1.4 |
| propene twist 30 / 60° | 7.0 / 27.0 | 7.0 / 27.2 | 6.0 / 18.8 | 6.7 / 20.3 | 7.1 / 23.9 | 7.1 / 26.8 | 3.8 / 11.3 | 6.4 / 24.6 |
| ethylene C=C 1.34 / 1.44 / 1.54 Å from 1.24 | 86.1 / 154.3 / 209.3 | 86.1 / 154.4 / 209.4 | 89.7 / 151.1 / 175.5 | 90.1 / 151.5 / 198.2 | 86.3 / 152.8 / 208.7 | 86.9 / 155.2 / 210.0 | 86.2 / 154.0 / 208.2 | 87.0 / 155.4 / 210.2 |

Predicted-only barriers are 70–85 % of the exact ones (better than the 35–75 % of closed-form guesses, still not
quantitative). Polishing is not monotone in the relative energies: one Newton step turns the unseen butadiene profile
negative before the second step repairs it. With the quadratic basis the unseen butadiene profile has the wrong sign
without polishing (−1.2 / −3.5 / −1.4).

"Cheap local step" = Lam ← Lam + a·P[sym(Lam(U² − 1))]/2 with backtracking; "Newton" = exact Newton step on the
gauged objective (needs the full Hessian, not a local operation). Every polishing step, cheap or not, costs one more
Lyapunov solve (section 5).

**(b) Best case: one molecule, all coordinates, flexible regressor.** Ethylene, kernel ridge regression from the 18
Cartesians to the 56 independent entries of Lam, 300 test geometries, tau 1e-2 (ridge chosen among four values on the
test set, so slightly optimistic):

| ensemble | regressor | N train | Lam error | looseness mean ± std (max) | not PD |
|---|---|---|---|---|---|
| jitter 0.05 Å | constant (mean Lam) | 2000 | 14.1 % | 31 ± 20 (151) | 0 |
| jitter 0.05 Å | linear | 2000 | 2.4 % | 1.16 ± 1.27 (11) | 0 |
| jitter 0.05 Å | quadratic | 300 / 2000 | 0.77 / 0.48 % | 0.10 ± 0.12 / 0.05 ± 0.07 (0.6) | 0 |
| jitter 0.05 Å | cubic | 2000 | 0.18 % | 0.006 ± 0.008 | 0 |
| jitter 0.05 Å + twist 0–60° | linear | 2000 | 5.6 % | 5.9 ± 6.1 (41) | 6 |
| jitter 0.05 Å + twist 0–60° | Gaussian kernel 0.6 Å | 100 / 300 / 1000 / 2000 | 2.9 / 1.3 / 0.52 / 0.31 % | 1.4 ± 1.3 / 0.32 ± 0.32 / 0.05 ± 0.06 / 0.02 ± 0.03 | 0 |
| jitter 0.02 Å | linear / quadratic | 300 | 0.38 / 0.05 % | 0.025 ± 0.026 / 0.000 ± 0.001 | 0 |

So the map is smooth and learnable when the regressor is flexible and sees the whole neighbourhood: about 300
samples per molecule for 0.3 kcal/mol, 1000 for 0.05. A linear response model is not enough at thermal amplitudes.
At tau = 1e-3 the numbers are about twice as large (quadratic, jitter 0.05 Å: 0.11 ± 0.15).

## 5. Cost (`s5_cost`)

Unit: one symmetric 4×4 eigendecomposition with vectors ≈ 9·4³ = 576 flops ("eig4"). Counts are multiplication
counts from the actual block sparsity, not timings.

| method | work per atom (C10H22: 32 atoms, 10 heavy) | per heavy atom |
|---|---|---|
| atom-only Lam, closed form (eig per atom + two rotations per bond) | 0.7 eig4 | 2.2 eig4 |
| atom + bond Lam, one G evaluation, U kept to 3 bonds, 5 PCG iterations (0.1 kcal/mol), tau 1e-2 | 44 eig4 | 140 eig4 |
| same, tau 1e-3 (cond(Lam) 270 → 13 iterations) | 104 eig4 | 330 eig4 |
| same + k polishing steps | × (k + 1), plus the Hessian solve for Newton steps | |
| dense diagonalisation of H for this molecule | 116 eig4 | 370 eig4 |

- With bonded-pair blocks Lam is not block diagonal and Lam U + U Lam = 2X has no local closed form. The zeroth,
  closed-form (atom-block) solve is off by 700–3000 kcal/mol. Preconditioned CG needs 4 / 5 / 7 iterations for
  1 / 0.1 / 0.01 kcal/mol at tau 1e-2 (polyene: 4 / 6 / 7), and 9 / 13 / 17 at tau 1e-3.
- U has to be kept to 3 bonds (truncation error 1.2–1.9 kcal/mol at 2 bonds, 0.01–0.03 at 3 bonds, 0.24 at 3 bonds
  for the polyene at tau 1e-3); 12 atom neighbours per atom in the alkane, about 7 eig4 per atom per iteration.
- A truncated or unconverged U gives an estimate that is no longer a bound.
- Consequence: bond-level evaluation costs 60–200 times the atom-level closed form, and it is cheaper than dense
  diagonalisation only beyond roughly 30 atoms. It scales linearly, like any density-matrix purification method.

## What this means for the proposed potential

- Keep: the gauge. A log-det (or equivalent) term with tau ≈ 1e-2 eV makes the certificate unique, interior and
  smooth at a cost of ≤ 0.3 kcal/mol in relative energies. Without it the regression target does not exist.
- A predictor must be nonlinear, see 2–3 bonds, reach about 1 % and be positive definite by construction
  (for example a factor or cluster-sum parametrisation; not tested here). One polishing step should stay in the design.
- The energy evaluation at the bond level needs an inner linear solve in any case. The alternative that is truly
  closed-form is the atom-only pattern, which earlier reports already showed is not quantitative for torsion
  (here: 8.2 / 30.2 / 39.4 against 7.1 / 27.5 / 42.0 for ethylene, 1.5 / 2.7 / 1.4 against 2.8 / 5.8 / 2.8 for butadiene).

## Limits of this test

- Toy nearest-neighbour orthogonal sp model, molecules of 2–10 heavy atoms, fixed mu. Canonical mu was not tested.
- The flexible-regressor results are for one molecule at fixed topology; transfer across molecules was only tested
  with the least-squares basis, where it fails. Whether a network closes that gap is open.
- The least-squares basis is one reasonable choice (up to fourth-moment words, 2-bond range), not an exhaustive search.
- Looseness statistics exclude the few predictions that were not positive definite (counts are given).
- The bond pattern itself is 18 kcal/mol loose in absolute energy for the C8 polyene and gives 5.7 instead of 6.1
  kcal/mol for its terminal twist; that is a limit of the pattern, not of the prediction.
