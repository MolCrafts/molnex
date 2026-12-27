# A fragment-free charge/response functional for the explicit Slater density (2026-12-26)

Theory and numerical checks only. No network was trained, no GPU used. Reference data: RHF/6-31G* (pyscf), the 256 dimers of `../dimerdecomp`, and ideal-geometry alkanes (C1–C16) and all-trans polyenes (C2–C20). The prior-art section rests on a web search done by a helper agent; what was read and what was not is marked there.

## 0. Verdict

- **Recommended: the "gated-hop" functional (section 1).** Directed pair transfers `p_ij ≥ 0`, each with the exact two-level energy `D p − 2t√(p(2−p))`, hopping `t` from the Slater-cloud overlap already in the model, coupled to the model's own Coulomb form. It needs no fragment definition and no chemical potential.
- **Proved:** convexity and uniqueness; exact charge conservation; charge transfer bounded by `2t²/D²`, so integer charges at separation whenever the donor–acceptor gap is positive; polarizability bounded linearly in chain length; a two-sided certified energy bracket at atom-pair cost.
- **Measured:**
  - Alkanes: fitted on C1–C4, the C16 longitudinal polarizability is predicted to −1.5 % (QEq with the same Coulomb matrix: ×9.7 too large).
  - Separation: transferred charge falls exponentially, as the RHF Mulliken charge does; QEq keeps 0.09 e at 15 Å.
  - 256 dimers, test half: 92 % of the summed relaxation energy, R² = 0.90, against 10 % and R² < 0 for the induction baseline.
- **Not better than a trivial baseline on energy.** A two-parameter power law in the exact density overlap reaches R² = 0.91 on the same test half. The functional's extra content is the moved charge and the response, not a better relaxation energy.
- **Charge transfer is only partly recovered:** correlation 0.53 with Mulliken (0.72 with Hirshfeld), slope 0.21, sign right in 88 % of the cases above 0.01 e, with element-level donor/acceptor levels. A fit to energies alone gets the direction wrong.
- **Novelty: a recombination, not a new object.** The pair term is Valone–Atlas 2004 (equally the Hubbard-dimer kinetic functional); its linear response is the bond-capacity / split-charge / ACKS2 class. Not found: the many-atom, directed, convex, self-consistent form with the hopping tied to density overlap.
- **The other three candidates reduce to published models** (section 2): overlap-gated quadratic bond flow is the bond-capacity model; the cloud-displacement shell model with the cloud's own restoring force gives polarizabilities 6–17 times too small; induced Slater dipoles are Thole/Drude with a different damping.

## 1. The gated-hop functional

### 1.1 Definition

Every ordered pair of atoms `i → j` whose clouds overlap carries one variable `p_ij ∈ [0, 2]`: electrons moved from donor `i` to acceptor `j`. Populations follow as

    N_i = Z_i + Σ_j (p_ji − p_ij)                      (no multiplier, no fragment; Σ_i N_i is fixed identically)

    E[p] = Σ_{i→j} [ Δ_ij p_ij − 2 t_ij √(p_ij (2 − p_ij)) ] + E_C[N(p)]

- `Δ_ij = I_i − A_j ≥ Δ_min > 0`: donor level of `i` minus acceptor level of `j`, two network outputs per atom. Moving charge either way costs energy linearly; this is the derivative discontinuity that charge equilibration lacks.
- `t_ij = K · O(R_ij; b_i, b_j)^γ`: hopping from the closed-form overlap `O` of the two Slater clouds (the same `O` as in the exchange term of `seam.py`). It vanishes exponentially, so no cutoff or switching function is needed for the physics.
- `E_C`: the Coulomb energy of `seam.py` (cores, clouds, self-energies), a positive-definite quadratic form in the populations: `E_C = g·n + ½ nᵀJn`, `J_ij = T(R_ij; b_i, b_j)`, `J_ii = 5b_i/16`.

The network's static charges are no longer normalised per fragment: all atoms start neutral and every charge is a sum of pair transfers.

### 1.2 Stationarity and the two-site derivation

Two electrons on two levels `0` and `D` coupled by `t` have ground-state energy `D − √(D² + 4t²)` and acceptor occupation `p = 1 − D/√(D² + 4t²)`. The constrained-search kinetic energy at fixed `p` is `−2t√(p(2−p))`. Checked by diagonalisation to 8 digits (`t5_theory.out`, item 1).

For the many-atom functional, `∂E/∂p_ij = 0` gives the same closed form per edge with a self-consistently shifted gap:

    D_ij = Δ_ij + ∂E_C/∂N_j − ∂E_C/∂N_i
    p_ij = 1 − D_ij / √(D_ij² + 4 t_ij²)     →  2 t²/D²      (second order)
    edge energy = D_ij − √(D_ij² + 4 t_ij²)  →  −2 t²/D      (second-order perturbation theory, Mulliken's charge-transfer energy)
    capacity   c_ij = −∂p/∂D = 4 t²/(D² + 4 t²)^{3/2}         (two-level sum-over-states polarizability)

- Net transfer between two atoms is `p_ij − p_ji ≈ 2t²(1/D_ij² − 1/D_ji²)`. To first order in the level difference this is `−8t²(χ_i − χ_j)/D̄³` with the Mulliken electronegativity `χ = (I + A)/2`: electronegativity equalisation with a derived bond stiffness `D̄³/(8t²)`.
- Two identical atoms exchange no net charge but still gain `2(D − √(D² + 4t²))` (item 3: −0.0198 Ha at `D = 0.5`, `t = 0.05`). QEq, split-charge and bond-capacity models give zero there.

### 1.3 Properties

**(a) No fragments.** Nothing in the definition refers to a molecule. In the tests the monomer membership is used only to build the frozen reference state.

**(e) Variational, unique.** `−√(p(2−p))` is convex on `[0, 2]`, the gap term is linear, `E_C` is a positive-definite quadratic of a linear map of `p`. So `E[p]` is strictly convex where `t > 0` and the minimiser is unique. Forces at the minimum are partial derivatives (envelope theorem). Check: 200 random six-atom problems reach the same minimum from two starts to 1e-9 Ha; the smallest eigenvalue of the Slater Coulomb matrix was 0.10 Ha.

**(b) Integer charges at separation.** At the minimum `p_ij ≤ 2t_ij²/D_ij²` for every edge with `D_ij > 0` (held on all 200 random problems). With `D ≥ Δ_min` the total transferred charge between two molecules is at most `(2/Δ_min²) Σ t²`, which decays as `e^{−2γ b R}`. There is no common chemical potential to equalise.
- The condition is necessary. If a donor level lies above an acceptor level (`D < 0`), an electron pair transfers at any distance where the edge exists. For real closed-shell molecules `I − A > 0`, so the model must enforce `Δ ≥ Δ_min`; the unconstrained fit violated the spirit of this (section 3.3).

**(c) Short-range transfer.** Present wherever clouds overlap, with the second-order form above and saturation beyond it.

**(d) Linear polarizability scaling.** The Hessian in `p` is `diag(1/c_e) + BᵀJB` with `B` the incidence matrix. Since `BᵀJB ⪰ 0`, the charge-flow polarizability obeys

    α_flow = dᵀ H⁻¹ d ≤ Σ_e c_e (a_e·F̂)²       (a_e = bond vector)

which is a sum over bonds, hence linear in chain length. Check (`t5_theory.out`, item 5): C4…C32 stay below the bound, α per carbon converges (10.7, 13.2, 15.2, 16.4 bohr³).
- The same bound states the weakness: the response is always that of an insulator. A long conjugated chain is represented only by large capacities, not by delocalisation.

**Solver and certificate.** For any trial population vector `s` and any transfers `x`,

    G(s) = Σ_e [ D_e(s) − √(D_e(s)² + 4t_e²) ] − ½ sᵀJs   ≤   E_min   ≤   E[x],      D_e(s) = Δ_e + (Bᵀ(g + Js))_e

Both sides cost one Coulomb matrix–vector product (atom pairs). The natural pairing is `x = p(D(s))`, closed form. The bracket held in every case tested (256 dimers × 7 iterates, 200 random problems).
- Newton on `s` needs one linear solve of size N_atoms per step. With `Δ_min = 0.25 Ha` the largest gap over the 256 dimers is 4.7 kcal/mol before any step, 0.02 after one, 3e-7 after two.
- Plain iteration `s ← B p(D(s))` converges only linearly (largest gap 1.8, 0.98, 0.57 kcal/mol after 1, 2, 3 steps; median 7e-9 after one). It is not enough on the compressed frames.
- Without the gap floor both fail: plain iteration diverges, Newton needs more than 7 steps on the worst dimers.
- Chains (quadratic problem): Jacobi-preconditioned conjugate gradient reaches 1 % in 2 iterations and 0.1 % in 3 for C4 to C48; the preconditioned condition number is 2.0–2.5, independent of length.
- A fixed number of steps is not the exact minimum. The energy is then an explicit function that autograd differentiates through; the envelope shortcut holds only to the order of the certified gap.

## 2. The other candidates

### 2.1 Bond-flow variables with an overlap-gated quadratic capacity

`E = Σ_e f_e²/(2c_e) + E_C`, `c_e ∝ O_e^{2γ}`. This is the bond-capacity model of Poier and Jensen (capacity = reference value × a distance function that goes to zero), which is split-charge equilibration with a distance-dependent bond hardness, which is ACKS2 with a sparse non-interacting response. **Not new.** It is also exactly the linearisation of the gated-hop functional. What the quadratic form lacks: saturation, the gap (its only protection at separation is `c → 0`), and any energy between identical partners.

### 2.2 Convex dual with a certified bound

The bracket of section 1.3. It is Fenchel duality applied to a separable convex term plus a quadratic; it works for QEq and the bond-capacity model as well. **A solver property, not a model.** I did not find it used as a certificate in an interatomic potential, but I did not search for that specifically.

### 2.3 Polarisation as a displacement of the cloud centre

Displacing the cloud `N g_b` by `d` against its own core gives the spring `k = Z N b³/6` (from `V(R; b) = b/2 − b³R²/12 + …`), so `α = 6N/(Z b³)`. No parameter, and wrong by a large factor:

| atom | b (bohr⁻¹) | α, rigid cloud (bohr³) | reference |
|---|---|---|---|
| H atom, exact density | 2.000 | 0.75 | 4.5 exact |
| H (role mean) | 2.941 | 0.24 | about 2.8 (Thole atom-in-molecule) |
| C | 1.921 | 0.85 | about 8.7 |
| O | 2.620 | 0.33 | about 5.7 |

A rigid shift is not how an atom polarises. With a free spring constant the model is the classical shell model with Slater damping. **Rejected as a derived model; with a fitted spring it is the shell/Drude model.**

### 2.4 Induced Slater dipoles

`Σ μ_i²/(2α_i)` plus the dipole kernels of `seam.py`. This is Thole-type induction with a density-derived damping (HIPPO, PENNe class). **Not new.** One fact to carry into the code: the Coulomb self-energy `c³μ²/48` of the dipole cloud already caps the on-site polarizability at `48/c³` (6.8, 2.7, 1.9 bohr³ for C, O, H at `c = b`). The alkane fit wants `c ≈ 0.42 b`, so the dipole cloud must be more diffuse than the charge cloud.

## 3. Numerical tests

### 3.1 Chains (`t1_chains.py`, `t1_chains_bonded.out`)

Linear response of the functional (capacities on bonded pairs, `c ∝ O`) plus induced Slater dipoles. Five global parameters fitted to the diagonal polarizabilities of the short chains, then applied unchanged. QEq: same Coulomb matrix and dipoles, refitted. Values in bohr³, `xx` is the chain axis.

Alkanes, fitted on C1–C4 (`c_CC` = 0.94, `c_CH` = 4.04 e²/Ha, `α_C` = 8.5 bohr³, dipole-cloud factor 0.42):

| n | RHF xx | model xx | error | RHF yy / zz | model yy / zz | QEq xx |
|---|---:|---:|---:|---|---|---:|
| 4 (fit) | 46.7 | 46.6 | −0.4 % | 39.9 / 40.6 | 39.8 / 40.8 | 98.6 |
| 8 | 99.5 | 98.6 | −1.0 % | 74.3 / 75.5 | 74.1 / 76.1 | 419 |
| 12 | 154.7 | 152.7 | −1.3 % | 108.4 / 110.0 | 108.0 / 111.1 | 1041 |
| 16 | 210.6 | 207.6 | −1.5 % | 142.4 / 144.5 | 141.9 / 146.1 | 2035 |

- Log-log exponent for n ≥ 6: RHF 1.09, model 1.08, QEq 2.24. Increment per carbon at the long end: 14.0, 13.7, 274.
- Charge flow carries about 41 % of the longitudinal value (85 of 208 at C16); the rest is on-site.

Polyenes, fitted on C2–C6:

| n | RHF xx | model xx | error | QEq xx |
|---|---:|---:|---:|---:|
| 8 | 232.7 | 235.7 | +1.3 % | 367 |
| 12 | 450.1 | 448.4 | −0.4 % | 907 |
| 14 | 574.5 | 567.1 | −1.3 % | 1295 |
| 20 | 984.9 | 950.8 | −3.5 % | 3016 |

- This fit is degenerate: the C–H capacity and the H polarizability ran to infinity (each CH group acts as one site), `c_CC` = 8.5 e²/Ha, nine times the alkane value. The first point (ethylene) is off by −8 %.
- The model's increment per carbon at C20 is 64 against 68 for RHF and falling behind: the RHF value is still growing superlinearly (exponent 1.59), the model's must become linear.
- **Alkane parameters on polyenes: −21 % at C2, −54 % at C8, −71 % at C20.** One overlap law does not cover saturated and conjugated bonds. The capacity has to depend on the local gap, i.e. `Δ` must be a network output per atom, not a constant per element.
- With flow variables on all pairs inside 5.5 bohr instead of bonded pairs only (`t1_chains.out`) the predictions are similar (alkane C16 +4.1 %, polyene C20 +3.4 %) but the fitted parameters are not physical (`c_CC` → 0, flow through geminal H···H pairs). Five parameters on 9–12 numbers are not well determined.

### 3.2 Separation (`t2_leak.py`, `t2_leak_f25.out`)

One hydrogen-bonded test dimer per system, monomer B moved rigidly away. Charge of monomer A in e.

| shift (Å) | RHF Mulliken, system 1 | gated-hop | QEq | RHF Mulliken, system 5 | gated-hop | QEq |
|---|---:|---:|---:|---:|---:|---:|
| 0 | −8.1e-2 | +3.8e-2 | +0.090 | +5.6e-2 | +2.8e-2 | −0.030 |
| 0.5 | +6.7e-3 | +7.3e-3 | +0.096 | +3.7e-3 | +4.2e-3 | −0.015 |
| 1 | +5.1e-3 | +9.2e-4 | +0.098 | +8.2e-4 | +4.6e-4 | −0.006 |
| 2 | +4.1e-4 | +1.0e-5 | +0.099 | +5.1e-6 | +4.5e-6 | +0.004 |
| 3 | +4.9e-6 | +9.5e-8 | +0.099 | +1.1e-6 | +3.9e-8 | +0.008 |
| 5 | 1.5e-11 | 0 | +0.098 | 1.1e-11 | 0 | +0.012 |
| 15 | 0 | 0 | +0.093 | 0 | 0 | +0.015 |

- QEq uses the same Coulomb matrix and the Koopmans electronegativity difference of the two monomers (2.05 and 0.32 eV). Its charge does not decay.
- The gated-hop charge decays exponentially like the reference, faster by one to two orders of magnitude at 1–3 Å in system 1. The exact zero from 5 Å is the 10 bohr edge list of the test script.
- Shifting all levels of A by 2 eV leaves the decay intact when `Δ_min = 0.25 Ha` (charge 4.8e-8 e at 3 Å). With the unconstrained fit (smallest gap 0.02–0.03 Ha) the same shift produced a constant 0.06 e out to the edge cutoff (`t2_leak.out`). Property (b) is a property of the gap floor.
- At contact the model has the wrong sign for the system-1 dimer shown.

### 3.3 The 256 dimers (`t3_dimers.py`)

- Target energy: the counterpoise-corrected relaxation `E_pol+ct` of `../dimerdecomp`.
- Target charge: **Mulliken** net charge of monomer A in the dimer SCF. It is exactly zero for the frozen Heitler–London density, so it measures relaxation only (rms 0.053 e overall, 0.10 e at 1.3–1.5 Å). The **Hirshfeld** difference SCF − Heitler–London correlates with it at 0.91 and is used as a second reference.
- Model: frozen monomers (role Slater exponents, Hirshfeld populations), gated-hop edges between the molecules only, `Δ_ij = I(element_i) − A(element_j)`. Seven global parameters: `K`, `γ`, five level differences. Fitted on 128 dimers (every second one after sorting by system and distance), tested on the other 128.
- Baselines: second-order induction with distributed monomer polarizabilities (no parameter; the 8–35 % baseline), and `−K·S_ρ^a` with the exact density overlap (two parameters).

Test half, main variant (energies and Mulliken charges fitted, `Δ_min = 0.25 Ha`; fitted `K` = 7.8 Ha, `γ` = 0.71):

| d_min (Å) | n | mean relaxation (kcal/mol) | induction | power law | gated-hop | rms residual: none / induction / power law / gated-hop | charge rms (e) | charge rms error | r |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| <1.3 | 8 | −41.4 | −3.8 | −36.8 | −50.0 | 45.5 / 41.9 / 11.6 / 13.2 | 0.055 | 0.040 | +0.67 |
| 1.3–1.5 | 21 | −28.2 | −2.4 | −23.5 | −25.8 | 36.7 / 34.2 / 11.3 / 7.6 | 0.086 | 0.078 | +0.46 |
| 1.5–1.7 | 24 | −20.6 | −1.8 | −20.4 | −16.5 | 33.2 / 30.9 / 5.9 / 10.0 | 0.060 | 0.035 | +0.84 |
| 1.7–2.0 | 28 | −6.3 | −0.9 | −6.6 | −4.6 | 11.7 / 10.7 / 3.0 / 4.1 | 0.030 | 0.037 | −0.31 |
| 2.0–2.5 | 24 | −0.94 | −0.30 | −1.08 | −0.62 | 1.5 / 1.2 / 1.1 / 0.5 | 0.011 | 0.009 | +0.56 |
| ≥2.5 | 23 | −0.04 | −0.07 | −0.03 | −0.01 | 0.11 / 0.12 / 0.15 / 0.11 | 0.003 | 0.003 | +0.20 |
| all | 128 | −12.6 | −1.2 | −11.6 | −11.6 | 24.2 / 22.5 / 6.2 / 6.5 | 0.048 | 0.041 | +0.53 |

- Recovered share of the mean relaxation per bin (shortest to longest): 121, 92, 80, 73, 66 % below 2.5 Å, against 9, 9, 9, 14, 32 % for induction.

Variants, test half:

| variant | parameters | R² energy | Σ model / Σ target | median abs. error (kcal/mol) | charge r, Mulliken / Hirshfeld | slope | sign right (|q| > 0.01 e) |
|---|---:|---:|---:|---:|---|---:|---:|
| induction baseline | 0 | −0.18 | 0.10 | 1.75 | — | — | — |
| power law in exact S_ρ | 2 | 0.91 | 0.92 | 0.58 | — | — | — |
| gated-hop, energy only, floor 0.02 | 7 | 0.93 | 0.94 | 0.68 | −0.37 / −0.65 | −0.28 | 13 % |
| gated-hop, energy only, floor 0.25 | 7 | 0.91 | 0.91 | 0.65 | −0.29 / −0.58 | −0.07 | 10 % |
| gated-hop, energy + charge, floor 0.02 | 7 | 0.91 | 0.93 | 0.74 | +0.54 / +0.70 | 0.26 | 81 % |
| **gated-hop, energy + charge, floor 0.25** | 7 | 0.90 | 0.92 | 0.63 | +0.53 / +0.72 | 0.21 | 88 % |
| levels per chemical role, floor 0.02 (one start) | 15 | 0.91 | 0.94 | 0.69 | +0.69 / +0.77 | 0.49 | 79 % |
| levels per chemical role, floor 0.25 (one start) | 15 | 0.79 | 0.87 | 0.82 | +0.55 / +0.65 | 0.38 | 85 % |
| + intramolecular flow and induced dipoles, floor 0.25 (one start) | 9 | 0.91 | 0.92 | 0.54 | +0.52 / +0.71 | 0.23 | 88 % |

What the numbers say:
- The energy is recovered at the 90 % level by every variant and by the power-law baseline alike. Relaxation on these compressed dimers is a smooth function of overlap; this data set cannot tell the functional from a pair term on the energy alone.
- The energy does not determine the direction of the transfer. Fitted to energies only, the model moves charge the wrong way in about 90 % of the significant cases. The charge must be supervised, or the levels must come from elsewhere.
- With charge supervision the direction is right in 80–88 %, the magnitude is underestimated (slope 0.2–0.5). Role-level levels improve the correlation (0.69) but 15 parameters on 128 dimers with two molecules is not a test of generality, and that run generalised worse with the floor.
- Adding intramolecular flow and on-site dipoles changes nothing measurable; the fitted values (dipole scale 14) are not physical. Polarisation is not identifiable next to the overlap-driven term on this data.
- Several fitted levels sit on the box bounds (H as a donor is switched off). Without a floor the optimiser drives carbon-donor gaps to 0.02–0.03 Ha, a near-resonant regime that fits slightly better and breaks properties (b) and the solver.

## 4. Novelty, per candidate

| Candidate | Verdict |
|---|---|
| Gated-hop functional | **Recombination.** The pair term, its closed form and the derivative-discontinuity argument are Valone and Atlas, J. Chem. Phys. 2004 (Eqs. 39–40; they credit Nalewajski and Coulson). The hopping term is the Hubbard-dimer kinetic functional. Directed/antisymmetric pair variables with built-in conservation: SQE, QTPIE, bond capacity, EPNN, PENNe. Overlap gating: QTPIE (of the electronegativity difference), bond capacity (of the capacity). Potential-shifted `I − A` denominators: SIBFA. Overlap power law for the energy: DensIP. **Not found:** the two-level term as a many-atom, directed, convex, self-consistent functional with density-overlap hopping, and the capacity `4t²/(D² + 4t²)^{3/2}` that follows. Valone and Atlas state that the many-atom extension was not pursued. |
| Overlap-gated quadratic bond flow | **Is the bond-capacity model** (= SQE with distance-dependent hardness = sparse ACKS2). |
| Convex dual with certificate | Standard duality. A solver feature that also applies to published models. |
| Cloud-displacement shell model | Parameter-free version is wrong by 6–17×; with a fitted spring it **is the shell/Drude model**. |
| Induced Slater dipoles | **Is Thole/HIPPO-type induction** with density damping. |

Limits of the search: Valone 2011 (JCTC), Morales and Martínez 2001/2004, the original bond-capacity and SQE papers, and the SIBFA equations were not read in full; several ML charge models (BAMBOO, AIMNet2, SpookyNet, kQEq, CENT2, 4G-HDNNP, QRNN, BpopNN, SCFNN) were not searched in this pass. "Not found" is not "does not exist".

## 5. Weaknesses

1. **No energy advantage shown.** On the 256 dimers a two-parameter overlap power law matches it.
2. **Charge transfer only half right** (r ≈ 0.5–0.7, slope 0.2–0.5), and wrong in direction unless charges are supervised. Only two chemical systems, and Mulliken charges in a small basis as the reference.
3. **Conjugation.** Linear scaling is built in, so long polyenes will be under-polarised beyond the fitted range, and the capacity does not transfer between saturated and conjugated bonds (−71 % at C20) unless the gap is environment-dependent. No aromatic or ring test was done.
4. **The gap floor is essential** for properties (b), for the two-step solver and for a sane fit, and it costs a little accuracy (R² 0.91 → 0.90). Species with a genuinely small gap (radicals, metals, ion pairs near a level crossing) are outside the model.
5. **Closed shells only.** The pair term moves electron pairs; `p ∈ [0, 2]` per edge with no bound on what one atom donates over many edges.
6. **Not tested:** forces, the intramolecular static charges produced by the functional itself (the dimer test used Hirshfeld monomer charges as the reference state), cost at scale, periodic systems, interplay with the exchange term (both are functions of the same overlap, so `K` and the exchange constant will be correlated in training).
7. **Fits are under-determined** in the chain test (5 parameters, 9–12 numbers) and partly at bounds in the dimer test.
8. A fixed step count is not the minimum; the envelope shortcut for forces holds only up to the certified gap.

## 6. Files

All in `/mdata/lijichen/molcrafts/molnex/benchmarks/dimer/theory/swarm/nofrag/`. Interpreter: `/mdata/lijichen/molcrafts/corpora/runtime/qm-venv/bin/python -IB`, `OMP_NUM_THREADS=1`.

| File | Content |
|---|---|
| `kernels.py` | Slater kernels `T`, `V`, overlap `O` and radial derivatives; self-test against quadrature |
| `ogh.py` | Coulomb matrix over charges and Slater dipoles, the functional, dual, Newton solver, plain iteration |
| `qm_dimers.py`, `ct/` | Mulliken, Löwdin, Hirshfeld charges of the 256 dimers (SCF, Heitler–London, superposition) |
| `qm_chains.py`, `chains/` | finite-field RHF/6-31G* polarizabilities, alkanes C1–C12, C14, C16; polyenes C2–C14, C20 |
| `data.py` | dimer data set and the half/half split |
| `t1_chains.py` | chain test; `RCUT=3.1` gives `t1_chains_bonded.out`, default gives `t1_chains.out` |
| `t2_leak.py` | separation scan; `TH=t3_m1ec_f25.json DFLOOR=0.25` gives `t2_leak_f25.out` |
| `t3_dimers.py <variant>` | dimer fits: `m1e`, `m1ec`, `m1rec`, `m2e`, `m2ec`; env `DFLOOR`, `TAG`, `NSTART`; outputs `t3_*.out/.json/.npz` |
| `t4_solver.py` | plain iteration, Newton, conjugate gradient; `t4_solver.out` |
| `t5_theory.py` | checks of the statements in sections 1 and 2; `t5_theory.out` |

Process note: my first chain-test run used unrestricted BLAS threads for about six minutes before I stopped it by its process id and reran it single-threaded.
