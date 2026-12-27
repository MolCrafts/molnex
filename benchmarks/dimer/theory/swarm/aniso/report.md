# Anisotropic closed-form exchange-repulsion from a compact atomic density: does it exist, and how good is it? (2026-12-26)

Theory and numerical checks only. No network was trained, no GPU was used. RHF/6-31G* with pyscf 2.15.1, on the 256 dimers of `../dimerdecomp` (formaldehyde + methanol, methanol dimer). The atomic parameters in every table are **fitted to each monomer's own density** (what a perfect network would output), then used unchanged in the dimer; the only numbers fitted to dimer energies are the one to seven global constants named in each table.

## 0. Verdict

- **It exists and it works.** Atoms that carry one Slater exponent with s, dipolar and quadrupolar components (10 numbers per atom), with the overlap taken from derivatives of the same scalar kernel `O(R;a,b)`, reproduce the exchange energy as well as the exact whole-molecule density overlap does: scatter factor 1.12 against 1.11, and 10 against 11 meV/atom for closest contacts beyond 1.7 Å. The isotropic one-Slater atom gives 1.19 and 41 meV/atom.
- **The gain is where the benchmark lives.** At 1.7–2.5 Å the error falls by a factor 3–4 (62 → 15 and 23 → 8 meV/atom) and the rigid-body force and torque errors halve (19/30/30 % → 7/15/15 % radial/transverse/torque). Below 1.5 Å anisotropy barely helps (131 → 108–114 meV/atom): there the density-overlap law itself is the limit (100 meV/atom with the exact density).
- **Density overlap is the right cheap primitive.** Among exact monomer quantities, density overlap (scatter 1.11) beats the exchange integral (1.13) and the squared orbital overlap (1.20). A compact orbital model (one or two Slater functions per localized orbital) is worse than the density model at higher cost (1.24 at best). Only a quantity that needs the dimer Fock operator does better (`T1 + E_X`: 1.04).
- **The power law can be replaced by a size-consistent form at no loss.** `K (Σ S)^α` is not extensive (two independent contacts: −0.6 to −1.3 %; n contacts: `n^(α−1)`). Multiplying every exponent by λ = 0.96 and using the overlap linearly is strictly pair-additive and scores the same (1.118 against 1.122).
- **One density for exchange and electrostatics: only partly.** A single Slater fitted to the density tail holds 1.45 × the valence electrons, so it cannot serve both. With the charge and dipole constrained, the s+p+d density gives exchange at the bound and electrostatics better than the role-typed Slater model below 1.7 Å (16 against 25 kcal/mol rms) but worse beyond 2 Å (4.8 against 2.0; 1.5 against 0.2 beyond 2.5 Å).
- **Novelty: low for the functional form.** Multipole operators acting on a Slater overlap kernel is the HIPPO Pauli construction (Rackers and Ponder 2019); overlap exchange and Coulomb from one anisotropic fitted density is GEM (2006); CMM (2024) does anisotropic Pauli repulsion from scaled electric multipoles at atom-pair cost in water MD. What is left is the combination and three specific findings (section 8).
- Not done: molecules other than these two, anything but H/C/O, network-predicted parameters, intramolecular pairs, true three-body tests, reference beyond RHF/6-31G* frozen-density exchange.

## 1. What was computed

**Reference** (`stageq.py`). For every dimer, at the dataset geometry and at 12 rigid displacements of monomer B (±0.01 bohr along x, y, z; ±0.005 rad about x, y, z through its centre of mass), with both monomer SCFs redone at each geometry:
- `E_exch = E_HL − E_A − E_B − E_elst` (Heitler–London energy of the frozen monomer orbitals, as in `../dimerdecomp`). It agrees with `../dimerdecomp/records.json` to 2·10⁻⁵ kcal/mol on all 256.
- `S_ρ = ∫ρ_A ρ_B` analytically from four-centre overlap integrals (all-electron and valence-only; agrees with the grid value of `../dimerdecomp` to 7·10⁻⁵ relative), `S² = Σ_ab ⟨a|b⟩²`, the exchange integral `E_X`, `T1`, `T2`, and range-separated exchange integrals at 11 values of ω.
- Central differences give the gradient of each quantity with respect to the rigid translation (3) and rotation (3) of B. "Radial" is the component along the line joining the centres of mass, "transverse" the other two, "torque" the three rotational components. Reference sizes (rms): 440 and 100 kcal/mol/Å, 180 kcal/mol/rad; for d_min ≥ 1.7 Å: 136, 21, 48.

**Atomic models** (`fitdens.py`, `kern.py`). Fitted to the valence density (C and O 1s removed) of each of the 512 monomers by weighted least squares on the relative error, in the density range a partner samples (3·10⁻⁵ to 0.2 e/bohr³, further than 0.8 bohr from C and O), with a weak (3 %) relative-error penalty elsewhere. Populations, dipoles and quadrupoles are linear (solved exactly at each step), exponents and off-centre positions non-linear (at most 20 trust-region steps). Two variants: unconstrained, and constrained ("q") to the number of valence electrons and, where the model has the freedom, to the dipole of the valence cloud.

| model | content | parameters per atom |
|---|---|---:|
| iso1 | one s cloud (N, b): the current `seam.py` density without its dipole | 2 |
| iso2 | two s clouds | 4 |
| sp | s + dipolar cloud, one exponent | 5 |
| spd | s + dipolar + quadrupolar cloud (traceless), one exponent | 10 |
| spd3 | the same with a separate exponent per rank | 12 |
| iso2spd | spd plus a second s cloud | 12 |
| oc1 | s cloud at the nucleus + one floating s cloud | 7 |
| oc2 | s cloud at the nucleus + two floating s clouds | 12 |

**Scores.** `E_model` has its global constants fitted by least squares on `ln E` over the 237 dimers with `E_exch > 0.05 kcal/mol`. "Scatter" is `exp(rms ln(E_model/E_exch))` on those; "cross-system" is the worse of fitting on one system and scoring the other; rms errors in meV/atom are over all 256 (rms `E_exch` itself: 588; 171 for d_min ≥ 1.7 Å, n = 150). Gradient errors are rms error over rms reference.

**A first version of the fit was discarded** (`v1/`). It fitted only the band and left the inside of the atoms free. The flexible models then fitted the band better and the dimers worse (two s clouds: band error 13 %, scatter 1.37; s+p+d plus a second s cloud: 8 %, 1.42), with negative populations inside the atoms where a compressed partner reaches. The one-exponent models were hardly affected (iso1q 1.17, spq 1.16, spdq 1.13). All numbers below are from the regularised fit.

## 2. Derivations

Atomic units. `g_b(r) = b³/(8π) e^{-br}` is the unit Slater cloud.

### 2.1 One bilinear form contains density overlap, exchange integral and orbital overlap

For two frozen closed-shell monomers with spin-summed one-particle density matrices `γ_X(r,r') = 2 Σ_a φ_a(r) φ_a(r')`, define for a kernel `w`

    X[w] = ½ ∫∫ γ_A(r,r') γ_B(r',r) w(|r−r'|) dr dr' = ½ Tr D_A K_w[D_B].

- `w = δ(r−r')` gives `½ S_ρ`, `S_ρ = ∫ρ_A ρ_B` (density overlap).
- `w = 1/r` gives `−E_X` (minus the exchange integral between the monomers).
- `w = 1` gives `2 S²`, `S² = Σ_ab ⟨a|b⟩²` (the leading term of the exchange-repulsion expansion in orbital overlap).
- `w = erf(ωr)/r` runs from `(4ω/√π) S²` (ω → 0) to `−E_X` (ω → ∞); `w = erfc(ωr)/r` runs from `−E_X` (ω → 0) to `(π/2ω²) S_ρ` (ω → ∞).

So "density or orbital?" is a question about the range of the kernel that weights the exchange hole `γ_A γ_B`, and it can be scanned with one parameter (section 4). The exact Heitler–London exchange is `E_exch = E_X + T1 + T2` (`../dimerdecomp/report.md`); only `E_X` is of the form `X[w]`.

### 2.2 Overlap and Coulomb kernels of two Slater clouds

In Fourier space `g̃_c(k) = c⁴/(k²+c²)²`. With `Δ = b² − a²`, partial fractions give

    Õ(k) = a⁴b⁴ [ 1/(Δ²(k²+a²)²) − 2/(Δ³(k²+a²)) + 1/(Δ²(k²+b²)²) + 2/(Δ³(k²+b²)) ],

and with `FT⁻¹[1/(k²+c²)] = e^{-cR}/(4πR)`, `FT⁻¹[1/(k²+c²)²] = e^{-cR}/(8πc)`:

    O(R;a,b) = a⁴b⁴/(8π) · [ (e^{-aR}/a + e^{-bR}/b)/Δ² + 4 (e^{-bR} − e^{-aR})/(Δ³ R) ],
    O(R;s,s) = s³/(64π) · e^{-sR} (1 + sR + s²R²/3).

The Coulomb kernel `T̃ = 4π Õ/k²` is done the same way (`4π/k² → 1/R`, `4π/(k²+c²) → e^{-cR}/R`, `4π/(k²+c²)² → e^{-cR}/(2c)`); it obeys `∇²T = −4πO`, and `T(R;a,∞) = V(R;a) = 1/R − e^{-aR}(1/R + a/2)` is the potential of one cloud. These are the same `T` and `O` as in `seam.py`, written as sums of two Yukawa-type terms instead of polynomials in `x, y`.

Every term is `e^{-cR}` or `e^{-cR}/R` times a constant, so the ladder

    f_n(R) = ((1/R) d/dR)^n F(R),   n = 0..4,   F ∈ {O, T, V}

is closed-form with **the same two exponentials and one square root** as `F` itself (generated symbolically: `gen_kern.py` → `kern_gen.py`). The `1/Δ³` cancellation for `a ≈ b` is handled by switching, for `|a−b|/(a+b) < 2.5·10⁻³`, to the equal-exponent form plus the quadratic correction in `a − b` (`kern.py`); the worst relative error near the switch is 2.5·10⁻⁸.

### 2.3 Multipolar clouds: contractions with O', O'', O''', O''''

An atomic component at `P` is

    ρ_c(r) = [ N − μ·∇_r + ½ Q:∇_r∇_r ] g_b(|r − P|)

(`N` electrons, `μ` the dipole of the cloud, `Q` a symmetric second-moment tensor; a traceless `Q` is the quadrupolar cloud, its trace would be a radial correction). Because `g_b(|r−P|)` depends on `r − P`, `∇_r = −∇_P`, and the overlap of two unit clouds depends only on `R = P_j − P_i`, so for components `i ∈ A`, `j ∈ B` and any of the kernels

    ⟨i|F|j⟩ = [N_i − μ_i·∇ + ½ Q_i:∇∇] [N_j + μ_j·∇ + ½ Q_j:∇∇] F(R),      ∇ = ∂/∂R.

For a radial function, `∂_α F = f₁ R_α`, `∂_α∂_β F = f₂ R_αR_β + f₁ δ_αβ`, `∂³F = f₃ RRR + f₂ (δR, 3 terms)`, `∂⁴F = f₄ RRRR + f₃ (δRR, 6 terms) + f₂ (δδ, 3 terms)`. With `a₁ = μ_i·R`, `b₁ = μ_j·R`, `q_i = R·Q_i·R`, `t_i = tr Q_i` (same for `j`):

    ⟨i|F|j⟩ =  N_i N_j f₀                                                   (s–s)
            + (N_i b₁ − N_j a₁) f₁                                          (s–p)
            − [ a₁ b₁ f₂ + (μ_i·μ_j) f₁ ]                                   (p–p)
            + ½ N_i (q_j f₂ + t_j f₁) + ½ N_j (q_i f₂ + t_i f₁)             (s–d)
            − ½ [ a₁ q_j f₃ + (a₁ t_j + 2 μ_i·Q_j·R) f₂ ]
            + ½ [ b₁ q_i f₃ + (b₁ t_i + 2 μ_j·Q_i·R) f₂ ]                   (p–d)
            + ¼ [ q_i q_j f₄ + (t_i q_j + t_j q_i + 4 R·Q_i·Q_j·R) f₃
                  + (t_i t_j + 2 Q_i:Q_j) f₂ ].                             (d–d)

`F = O` gives the density overlap `S_ij`, `F = T` the cloud–cloud Coulomb energy, `F = V` (with the other site a point core) the core–cloud energy: **exchange and electrostatics, including penetration, come from the same parameters and the same two exponentials per atom pair.** The force needs one more rung (`f₅`), or automatic differentiation.

An off-centre s cloud is the same thing resummed: `g(r − P − d) = Σ_n (−d·∇)ⁿ g(r−P)/n!`, i.e. all multipole ranks with fixed ratios `μ = N d`, `Q = N d d`, …; it needs only `f₀` but one kernel evaluation (two exponentials, one square root) per pair of clouds.

### 2.4 Checks against numerical quadrature (`verify_kern.py`, output in `verify_kern.out`)

| check | result |
|---|---|
| `O`, `T` against a 1D Fourier integral (7 exponent pairs, R = 0.7–5.5 bohr) | ≤ 7·10⁻¹⁴ away from degeneracy; 2.5·10⁻⁸ at the near-degenerate switch |
| ladders `f₁..f₄` of `O`, `T`, `V` against 8th-order finite differences | ≤ 1.1·10⁻¹¹ |
| full contraction, overlap and Coulomb, against 3D two-centre Becke quadrature (random N, μ, non-traceless Q; all rank pairs up to d–d; unequal and equal exponents) | ≤ 1.5·10⁻⁹ |
| potential of a multipolar cloud: `−∇²φ/4π = ρ` | 1.6·10⁻⁷ (finite-difference limited) |
| `∫ O d³R = 1` | 1 − 10⁻¹⁶ |

The dimer code path (`evalmodels.py`) uses the same `kern.overlap` and `kern.coulomb` functions that these checks exercise. Off-centre clouds use only the s–s term.

## 3. The ladder

Form: `E = K (Σ_ij S_ij)^α`, two global constants. "S ratio" is the model overlap over the exact valence density overlap (median, and its scatter factor): it measures the density model alone, before any energy enters.

| step | model | par./atom | density error in the band, % (median) | S ratio: median, scatter | α | scatter | cross-system | rms meV/atom | rms, d_min ≥ 1.7 Å | radial / transverse / torque error % |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| (i) | exact S_ρ, all electrons | – | – | – | 0.926 | 1.109 | 1.110 | 43 | 9.1 | 10 / 17 / 16 |
| (i) | exact S_ρ, valence | – | – | – | 0.944 | 1.110 | 1.113 | 53 | 11.2 | 15 / 21 / 20 |
| (ii) | iso1q | 2 | 20.4 | 0.81, 1.229 | 0.981 | 1.188 | 1.206 | 77 | 40.6 | 12 / 24 / 25 |
| (ii) | iso1 (unconstrained) | 2 | 17.3 | 1.18, 1.183 | 0.928 | 1.209 | 1.228 | 98 | 35.1 | 19 / 35 / 31 |
| | iso2q | 4 | 13.0 | 0.92, 1.222 | 0.927 | 1.244 | 1.282 | 94 | 38.6 | 17 / 34 / 34 |
| (iii) | spq | 5 | 19.7 | 0.86, 1.186 | 0.982 | 1.159 | 1.177 | 74 | 31.4 | 13 / 23 / 21 |
| (iii) | **spdq** | 10 | 17.3 | 0.96, 1.122 | 0.960 | **1.122** | 1.140 | 63 | **10.0** | 15 / 23 / 22 |
| (iii) | spd (unconstrained) | 10 | 15.5 | 1.24, 1.141 | 0.917 | 1.158 | 1.178 | 70 | 12.7 | 15 / 28 / 26 |
| (iii) | spd3q | 12 | 12.9 | 0.93, 1.134 | 0.954 | 1.152 | 1.189 | 61 | 13.1 | 14 / 19 / 19 |
| | iso2spdq | 12 | 11.4 | 0.96, 1.145 | 0.930 | 1.178 | 1.202 | 65 | 18.2 | 17 / 19 / 19 |
| (iv) | oc1q | 7 | 12.1 | 0.92, 1.276 | 0.915 | 1.281 | 1.394 | 96 | 10.0 | 23 / 25 / 26 |
| (iv) | oc2q | 12 | 11.6 | 0.93, 1.467 | 0.890 | 1.425 | 1.665 | 115 | 13.5 | 28 / 30 / 30 |
| (iv) | oc2q, form `K Σ_ij S_ij^α` | 12 | 11.6 | – | 0.922 | 1.178 | 1.198 | 72 | 8.6 | 18 / 23 / 22 |
| (v) | exact S² (orbital overlap) | – | – | – | 1.087 | 1.203 | 1.215 | 116 | 16.3 | 36 / 40 / 37 |
| (v) | exact −E_X (exchange integral) | – | – | – | 1.035 | 1.129 | 1.138 | 85 | 12.1 | 27 / 30 / 28 |
| (v) | exact T1 + E_X (needs the dimer Fock operator) | – | – | – | 0.993 | 1.041 | 1.042 | 28 | 4.3 | 9 / 10 / 9 |

All rows, including the unconstrained variants of every model: `analyse.out`.

- **Rank matters, radial flexibility does not.** s → s+p → s+p+d at one exponent: 1.188 → 1.159 → 1.122, and the S ratio scatter 1.229 → 1.186 → 1.122. A second s cloud (iso2q, 4 parameters) fits the monomer density better than s+p+d does (13 % against 17 %) and gives a worse dimer overlap (1.244). So the gain is angular, and a better monomer fit does not imply a better overlap.
- **More than ten parameters per atom made things worse here.** Separate exponents per rank or an added s cloud fit the band to 11–13 % but give 1.15–1.18 and, in 8–15 dimers, a total overlap that is zero or negative. These fits are less well conditioned; a network trained on energies would not necessarily land in the same place.
- **Off-centre clouds lost to multipoles in this test.** One or two floating s clouds fit the band as well as spd3 (12 %), but 30 % of atom pairs get a negative overlap (clouds with negative population) and the power-of-sum form fails (1.28, 1.43). In the atom-pair form two floating clouds reach 1.178 and are good at d_min ≥ 1.7 Å (8.6 meV/atom). The position fit is non-convex and was stopped at 20 steps, so this is a statement about these fits, not a proof.
- **Error of the selected forms by distance** (rms in meV/atom, mean signed error in brackets):

| form | constants | < 1.5 Å | 1.5–1.7 | 1.7–2.0 | 2.0–2.5 | ≥ 2.5 |
|---|---:|---:|---:|---:|---:|---:|
| rms E_exch itself | – | 1026 | 684 | 267 | 79 | 5 |
| exact valence S_ρ: `K S^α` | 2 | 100 (−58) | 45 (−16) | 16.6 (+3.9) | 7.9 (+4.0) | 0.7 |
| iso1q: `K (Σ S_ij)^α` | 2 | 131 (+4) | 72 (−16) | 62 (−21) | 23 (−7) | 1.1 |
| iso1q: `Σ k_zz' S_ij^α` | 7 | 91 (+19) | 88 (+24) | 35 (−9) | 17 (−2) | 0.3 |
| spdq: `K (Σ S_ij)^α` | 2 | 114 (−34) | 69 (+2) | 14.5 (+2.8) | 7.9 (−2.6) | 0.4 |
| spdq: `K Σ S_ij^α` | 2 | 108 (−37) | 59 (−1) | 13.7 (+1.4) | 8.0 (−2.5) | 0.4 |
| spdq, λ = 0.96: `K Σ S_ij` | 1 | 109 (−35) | 62 (+3) | 15.1 (+3.5) | 7.0 (−1.5) | 0.2 |
| spdq, λ = 0.96: `Σ k_zz' S_ij` | 6 | 91 (−28) | 73 (+6) | 18.2 (+4.6) | 5.8 (−0.9) | 0.3 |

- **Rigid-body gradients** (relative rms error in %, radial / transverse / torque):

| form | all dimers | d_min ≥ 1.7 Å |
|---|---|---|
| exact S_ρ, all electrons | 10 / 17 / 16 | 6 / 10 / 9 |
| exact S_ρ, valence | 15 / 21 / 20 | 10 / 12 / 13 |
| iso1q: `K (Σ S_ij)^α` | 12 / 24 / 25 | 19 / 30 / 30 |
| iso1q: `Σ k_zz' S_ij^α` | 14 / 20 / 19 | 13 / 26 / 24 |
| spdq: `K (Σ S_ij)^α` | 15 / 23 / 22 | 9 / 18 / 18 |
| spdq: `K Σ S_ij^α` | 14 / 20 / 19 | 7 / 15 / 15 |
| spdq, λ = 0.96: `K Σ S_ij` | 14 / 21 / 20 | 8 / 16 / 16 |
| spdq, λ = 0.96: `Σ k_zz' S_ij` | 14 / 18 / 17 | 10 / 16 / 17 |

  Over all dimers the gradient error is set by the most compressed frames, where every density-overlap form is 14–25 % off and anisotropy changes little. Beyond 1.7 Å the anisotropic atoms halve the error and sit 3–6 points above the exact valence density.

**Monomer fit quality** (512 monomers; rms relative error of the valence density, median [90th percentile]):

| model | band 3·10⁻⁵–0.2 | 10⁻⁴–10⁻³ | 10⁻³–10⁻² | 10⁻²–10⁻¹ | inside (ρ > 0.1), L2 relative | electrons / valence electrons | dipole error, e·bohr |
|---|---:|---:|---:|---:|---:|---:|---:|
| iso1q | 20.4 [33.8] | 19.2 | 25.9 | 20.0 | 0.55 | 1 | 0.41 |
| iso2q | 13.0 [30.6] | 11.5 | 13.7 | 12.9 | 0.44 | 1 | 1.15 |
| spq | 19.7 [24.8] | 18.2 | 24.1 | 19.7 | 0.56 | 1 | 0 |
| spdq | 17.3 [19.7] | 15.6 | 19.3 | 18.4 | 1.08 | 1 | 0 |
| spd3q | 12.9 [15.5] | 10.1 | 13.8 | 13.9 | 0.59 | 1 | 0 |
| iso2spdq | 11.4 [14.8] | 9.5 | 13.5 | 12.1 | 0.66 | 1 | 0 |
| oc1q | 12.1 [17.3] | 10.7 | 13.3 | 11.0 | 0.42 | 1 | 0 |
| oc2q | 11.6 [14.4] | 10.1 | 12.8 | 10.5 | 0.41 | 1 | 0 |
| iso1 | 17.3 [32.4] | 17.1 | 19.0 | 15.9 | 1.53 | 1.45 | 19.7 |
| spd | 15.5 [17.8] | 15.0 | 16.0 | 15.7 | 1.41 | 1.44 | 18.8 |

- No compact model fits this density closely: 11–20 % relative error where the partner samples it. The overlap is more forgiving than the density (S ratio scatter 1.12 for a 17 % density error), because it is an integral.
- **A one-exponent atom fitted to the tail holds 1.45 × the valence charge.** The valence density falls faster inside than its tail extrapolates. This is why the constrained variant has a worse band fit and a different α (0.98 against 0.93 for iso1), and it is the concrete obstacle to "one density for everything" at this size.
- Anisotropy removes the worst monomers: the 90th percentile of the band error falls from 34 % (iso1q) to 20 % (spdq).

## 4. Is density overlap the right primitive?

**Exact monomer quantities** (`exactq.py`; `K X^α`, two constants):

| X | α | scatter | cross-system | rms meV/atom | radial / transverse / torque error % |
|---|---:|---:|---:|---:|---|
| S_ρ, all electrons (w = δ) | 0.926 | 1.109 | 1.110 | 43 | 10 / 17 / 16 |
| S_ρ, valence | 0.944 | 1.110 | 1.113 | 53 | 15 / 21 / 20 |
| −E_X (w = 1/r) | 1.035 | 1.129 | 1.138 | 85 | 27 / 30 / 28 |
| S² (w = 1) | 1.087 | 1.203 | 1.215 | 116 | 36 / 40 / 37 |
| T1 = 2 Tr[(S⁻¹ − 1) F⁰] | 1.011 | 1.076 | 1.080 | 49 | 16 / 17 / 16 |
| T1 + E_X | 0.993 | 1.041 | 1.042 | 28 | 9 / 10 / 9 |

**Scan of the kernel range** (section 2.1; energies only). The limits are reproduced numerically: `X_LR(0.05)/((4ω/√π) S²) = 0.997`, `X_SR(8)/((π/2ω²) S_ρ) = 0.990`.

| ω (bohr⁻¹) | erf(ωr)/r: scatter | erfc(ωr)/r: scatter |
|---:|---:|---:|
| 0.05 | 1.202 | 1.124 |
| 0.2 | 1.193 | 1.109 |
| 0.45 | 1.171 | 1.097 |
| 0.7 | 1.156 | **1.096** |
| 1.0 | 1.145 | 1.098 |
| 2.5 | 1.133 | 1.104 |
| 8.0 | 1.129 | 1.108 |

- The scatter falls monotonically from the orbital end (w = 1, 1.20) through the exchange integral (1.13) to the density end (1.11), with a shallow minimum at a short-range kernel of range about 1.4 bohr (1.096). **The more local the weighting of the exchange hole, the better it tracks E_exch**; the density overlap is within 0.013 of the best member of the family.
- The fitted exponent crosses 1 inside the family (1.09 → 1.035 → 0.93): α < 1 is a property of the δ kernel, not of exchange.
- Using both, `ln E = 0.73 ln S_ρ + 0.25 ln S² + c`, gives 1.097: little independent information.
- The remaining factor 1.04 needs `T1`, i.e. the Fock operator in the dimer: two-electron and nuclear-attraction terms that no bilinear form of two monomer density matrices contains.

**A compact orbital model** (`orbfit.py`). Boys-localized valence orbitals; each replaced by Slater-type functions with the same kernel `O` (a 1s Slater orbital is `g_ζ` up to a constant, so `⟨φ_a|φ_b⟩ = L_a L_b O(R;ζ_a,ζ_b)` and `S²_model = Σ_ab ⟨φ_a|φ_b⟩²` is closed-form).

| orbital model | centres per monomer | par. | orbital fit error % | S²_model / S²: median, scatter | scatter of `K (S²_model)^α` | radial / transverse / torque error % |
|---|---:|---|---:|---|---:|---|
| one s function at the centroid | 6.8 | 5 per orbital | 57 | 1.09, 1.66 | 1.446 | 22 / 39 / 35 |
| s+p at the centroid | 6.8 | 8 | 43 | 0.57, 1.63 | 1.739 | 63 / 79 / 71 |
| s+p+d at the centroid | 6.8 | 13 | 36 | 0.56, 1.56 | 1.495 | 47 / 66 / 66 |
| s on each atom of the orbital | 11.7 | 2 per centre | 59 | 0.49, 2.02 | 2.209 | 52 / 64 / 73 |
| s+p on each atom of the orbital | 11.7 | 5 per centre | 25 | 1.02, 1.20 | 1.241 | 33 / 39 / 37 |
| exact orbitals | – | – | – | 1, 1 | 1.203 | 36 / 40 / 37 |

- A localized orbital is a two-centre object with a node structure; one compact function reproduces it to 36–57 %, and the squared overlap doubles that error. With s+p functions on both atoms of every bond (about 58 numbers per monomer, 137 centre pairs per dimer against 24–36 atom pairs) the model reaches the exact S², whose ceiling (1.20) is below the density's.
- **A compact atomic model of the orbital quantity exists, costs about five times more pair evaluations, and is worse.** It is also what HIPPO does (pseudo-orbital overlap, `S²/R`); the `1/R` there plays the role of the 1/r kernel that improves 1.20 to 1.13 above.

## 5. Non-additivity and size consistency

**Derivation.** Let a system consist of independent contacts c = 1..n (no overlap between different contacts). The exact frozen exchange is additive, `E = Σ_c E_c`, because the determinant factorises. Any model that sends the total overlap through one function, `E = f(Σ_c S_c)`, is additive only if `f` is linear. For `f = K S^α`, α < 1, it is strictly sub-additive: `(S₁+S₂)^α < S₁^α + S₂^α`, and for n equal contacts `E_model/E_exact = n^(α−1)`.
- A spectator fragment with no overlap changes nothing: the form is not broken by distant inert matter.
- It is broken by a second contact inside the same sum. That happens (a) if the sum runs over the whole system, as it must when no molecule labels exist; (b) per molecule pair, when two large molecules touch at two places; (c) it also leaves the term undefined inside a molecule.
- A form `E = Σ_p f(S_p)` over local objects p (atom pairs, atoms) is additive for any f, because overlaps decay exponentially. The price is that for α ≠ 1 the result depends on how the density is cut into atoms.

**Numbers.** Exact partition first: Hirshfeld atoms of the exact valence densities (`exactpart.py`; the pair sums reproduce S_ρ to 6·10⁻⁵), so no fitting error enters.

| density | form | constants | α | scatter | cross-system | rms meV/atom | d_min ≥ 1.7 Å |
|---|---|---:|---:|---:|---:|---:|---:|
| exact, Hirshfeld | `K (Σ_ij S_ij)^α` (molecule pair) | 2 | 0.944 | 1.110 | 1.113 | 53 | 11.2 |
| | `K Σ_ij S_ij^α` (atom pair) | 2 | 0.939 | 1.103 | 1.108 | 51 | 12.1 |
| | `K/2 Σ_i (Σ_j S_ij)^α` (atom) | 2 | 0.941 | 1.105 | 1.110 | 52 | 11.6 |
| | `K Σ_ij S_ij (s_i s_j)^((α−1)/2)` | 2 | 0.941 | 1.105 | 1.110 | 52 | 11.6 |
| | `K Σ_ij S_ij` (α = 1) | 1 | 1 | 1.187 | 1.193 | 71 | 23.6 |
| | `Σ_ij k_zz' S_ij^α` | 7 | 0.945 | 1.082 | 1.087 | 43 | 7.9 |
| spdq | `K (Σ_ij S_ij)^α` | 2 | 0.960 | 1.122 | 1.140 | 63 | 10.0 |
| | `K Σ_ij S_ij^α` (signed) | 2 | 0.953 | 1.112 | 1.131 | 58 | 9.6 |
| | `K/2 Σ_i (Σ_j S_ij)^α` | 2 | 0.956 | 1.116 | 1.135 | 60 | 9.7 |
| | `K Σ_ij S_ij` (α = 1) | 1 | 1 | 1.161 | 1.163 | 85 | 20.4 |
| | `Σ_ij k_zz' S_ij^α` | 7 | 0.950 | 1.096 | 1.114 | 54 | 11.6 |
| | **λ = 0.96, `K Σ_ij S_ij`** | 1 (+λ) | 1 | 1.118 | 1.127 | 59 | 10.1 |
| | **λ = 0.96, `Σ_ij k_zz' S_ij`** | 6 (+λ) | 1 | 1.091 | 1.103 | 54 | 11.7 |
| iso1q | `K (Σ_ij S_ij)^α` | 2 | 0.981 | 1.188 | 1.206 | 77 | 40.6 |
| | `Σ_ij k_zz' S_ij^α` | 7 | 0.954 | 1.128 | 1.136 | 60 | 23.8 |
| | λ = 0.98, `Σ_ij k_zz' S_ij` | 6 (+λ) | 1 | 1.137 | 1.149 | 75 | 23.8 |

- **The convention does not matter for accuracy.** Sum of atom-pair powers, power of the atom sum and power of the molecule sum agree to 0.01 in scatter, with the same α to 0.006, on the exact partition and on the fitted atoms. The ambiguity is real in principle and negligible here; the size-consistent conventions are, if anything, slightly better.
- **Two independent contacts** (4000 random pairs of dimers placed far apart, exact energy `E_p + E_q`): one power over the total gives −0.61 % (iso1q; 5th–95th percentile −1.35 to −0.02) and −1.28 % (spdq; −2.80 to −0.04). With α = 0.96 the deficit is 2.7 % at n = 2, 8.8 % at n = 10, 17 % at n = 100 equal contacts; with the literature α = 0.93 it is 4.7 %, 15 %, 28 %. The atom-pair and atom forms give exactly zero.
- **Signed powers are a defect of the atom-pair power form for anisotropic atoms.** With multipolar clouds 752 of 7680 atom pairs have `S_ij < 0`, and `d|S|^α/dS` diverges at `S = 0` for α < 1: a force singularity on a surface that trajectories cross. The atom form `(Σ_j S_ij)^α` has it only where an atom's total overlap changes sign.
- **Proposed replacement: soften the clouds and stay linear.** `S^α` with `S ~ e^{-bR}` decays as `e^{-αbR}`, so the same change of slope is obtained by evaluating the overlap with every exponent multiplied by λ ≈ α and using it linearly. This is exactly pair-additive, has no sign problem and no fragment labels. With one constant it scores 1.118 (plain linear overlap: 1.161; power of sum: 1.122); with element-pair constants 1.091, cross-system 1.103. λ was scanned on a grid of step 0.02; 0.96 is best for spdq, 0.98 for iso1q and spq.
- **Element-pair constants.** For isotropic atoms they spread over a factor 3.2 (HO 6.2 to CC 20.0 Eh), for s+p+d atoms over 1.6 (HO 5.8 to CC 9.0; with λ = 0.96: 6.3 to 12.2). AVDO's objection to atom-centred densities (many types, constants varying two-fold) is largely an objection to isotropic atoms.

## 6. Electrostatics from the same fitted density

Point cores (valence charge) plus the constrained clouds, Coulomb energy with the kernels `T` and `V` of section 2; rms error against the exact frozen-density `E_elst`, kcal/mol. The two `../dimerdecomp` columns are its Hirshfeld point multipoles and its role-typed Slater penetration model.

| d_min (Å) | n | rms E_elst | multipoles l ≤ 2 | l ≤ 2 + role Slater | iso1q | spq | spdq | spd3q | iso2spdq | oc1q | oc2q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| < 1.5 | 59 | 98.2 | 99.3 | 25.0 | 41.5 | 29.4 | 16.0 | 16.9 | 9.7 | 18.3 | 13.5 |
| 1.5–1.7 | 47 | 68.9 | 73.0 | 19.3 | 37.8 | 29.7 | 13.7 | 19.2 | 8.1 | 15.9 | 13.4 |
| 1.7–2.0 | 57 | 24.1 | 26.3 | 7.0 | 14.2 | 12.8 | 11.1 | 7.9 | 6.0 | 5.4 | 4.7 |
| 2.0–2.5 | 48 | 6.5 | 6.9 | 2.0 | 3.5 | 3.9 | 4.8 | 2.2 | 2.3 | 2.0 | 1.6 |
| ≥ 2.5 | 45 | 1.1 | 0.3 | 0.2 | 1.5 | 0.7 | 1.5 | 0.6 | 0.6 | 0.3 | 0.4 |

- The density that is best for exchange at ten parameters (spdq) is not the best for electrostatics: good below 1.7 Å, twice as bad as the role-typed model at 2.0–2.5 Å and wrong by more than the point multipoles beyond 2.5 Å. Its quadrupoles were fitted to the tail of the density, not to the potential, and nothing constrains the molecular quadrupole.
- The models that carry electrostatics best (two radial functions, or floating clouds: 6–10 at short range, 0.3–0.6 beyond 2.5 Å) are the ones that are less stable for exchange.
- So **(c) holds in the sense that one parameter set and one kernel family give both terms at a useful level, not in the sense that one monomer-fitted density is optimal for both.** In a trained model the two terms would pull the shared parameters; this test cannot say where they would settle.

## 7. Proposed term

Per atom the network outputs `N_i ≥ 0`, one exponent `b_i`, a vector `μ_i` and a traceless symmetric tensor `Q_i` (built equivariantly, as `seam.py` already does for its dipole): 10 numbers. Global: λ and one constant per element pair.

    ρ_i(r)  = [ N_i − μ_i·∇ + ½ Q_i:∇∇ ] g_{b_i}(|r − R_i|)                     (valence cloud; point core Z_i)
    E_exch  = Σ_{i<j} k_{z_i z_j} · ⟨i|O_λ|j⟩,      O_λ(R) = O(R; λ b_i, λ b_j)
    E_elst  = Σ_{i<j} [ Z_i Z_j/R − Z_i ⟨j|V⟩ − Z_j ⟨i|V⟩ + ⟨i|T|j⟩ ]            (same N, μ, Q, b; λ = 1)

with `⟨i|F|j⟩` the contraction of section 2.3. On these dimers, with oracle parameters: scatter 1.09 (cross-system 1.10), 54 meV/atom overall and 12 for d_min ≥ 1.7 Å, gradients 10/16/17 % for d_min ≥ 1.7 Å; the isotropic term of the current model with the same number of constants: 1.13–1.14, 24 meV/atom, 13/26/24 %.

- **Why linear and softened rather than a power:** extensive and pair-additive by construction, smooth where `S_ij` changes sign, no fragment labels, usable inside a molecule, and as accurate as the power law here.
- **Cost** (`cost.py`, numpy, one thread, 2·10⁵ pairs): isotropic s–s 101 ns per pair; s+p+d contraction 448 ns, **4.5 ×**, with the same two exponentials and one square root per atom pair (the extra work is polynomial and 3×3 contractions). Off-centre clouds cost m² full kernel evaluations: 4 × for two clouds per atom, 9 × for three. Sharing the kernel ladder between `O`, `T` and `V` (same `e^{-aR}`, `e^{-bR}`, `1/R`) makes exchange nearly free once the anisotropic electrostatics is computed. Forces by automatic differentiation roughly double it, as for the isotropic term.
- **Cheaper variant:** s+p only (5 numbers, ladder to `f₂`): 1.16 and 31 meV/atom for d_min ≥ 1.7 Å with one constant, 1.12 and 16 meV/atom with element-pair constants (λ = 0.98). With one constant most of the gain between 1.7 and 2.5 Å comes with the quadrupole; element-pair constants recover part of it.

## 8. What is new, strictly

Sources: `../priorart/seam-verified.md`, plus two papers read for this report (HIPPO Pauli paper, PMC6386640, first 100k characters; CMM, arXiv 2406.15944 HTML, first 100k characters).

| element of the proposal | status | who |
|---|---|---|
| Multipole operators (charge, dipole, quadrupole) acting on a closed-form Slater overlap kernel, unequal exponents, atom-pair cost | **Published** | HIPPO Pauli repulsion (Rackers and Ponder, J. Chem. Phys. 150, 084104, 2019): "exactly analogous" to multipole electrostatics, "the only difference is the kernel". Their kernel is pseudo-orbital overlap, `S²/R`; ours is density overlap, linear. |
| Exchange proportional to the overlap of an anisotropic fitted density, Coulomb from the same density, closed-form integrals | **Published** | GEM-0 / GEM* (Hermite Gaussians, `K·S`, stated explicitly). Ours is a minimal Slater basis (one exponent per atom) instead of a large Gaussian auxiliary basis. |
| Anisotropic Pauli repulsion from the electric multipoles at atom-pair cost, in MD | **Published** | CMM (2024): Pauli multipoles are scaled electric multipoles, kernel is the short-range part of the damped Coulomb tensor, equal-exponent approximation. MASTIFF: spherical-harmonic prefactors on an isotropic Slater overlap. |
| Density-overlap law with α ≈ 0.93 | **Published** | AVDO, DensIP (whole-molecule density). |
| Parameters per atom predicted by a network | Published as a concept | IPML, CLIFF (isotropic, α = 1), Regularized-by-Physics (HIPPO form, topological graph), DensIP (Gaussians, l ≤ 3, whole-molecule overlap, not MD speed). |

So the form is **HIPPO's construction with GEM's kernel choice in a minimal Slater basis**; it is not a new functional form, and a referee would say so. What this work adds, none of which was found stated in the sources read:

1. A measured ladder on one data set showing that atom-centred s+p+d Slater clouds with one exponent recover the whole-molecule density-overlap result (1.12 against 1.11; 10 against 11 meV/atom beyond 1.7 Å), that the gain is angular and not radial, and that the spread of element-pair constants halves. This answers AVDO's objection to atom-centred densities with numbers.
2. The size-consistency defect of the published power law, quantified, and a linear softened-exponent replacement that is pair-additive and equally accurate.
3. The kernel-range scan placing density overlap, exchange integral and squared orbital overlap on one axis, with the result that the local end is best.
4. The combination itself inside a force-trained total-energy MLIP with geometry-dependent parameters learned without density labels remains unpublished as far as `seam-verified.md` could establish. That claim is the same narrow one as before; this work makes its exchange term anisotropic at 4.5 × the pair cost.

Not searched again for this report: citation graphs of HIPPO, GEM and CMM, and 2026 journals without arXiv versions.

## 9. What it still cannot do

- **Closest contacts.** Below 1.5 Å every density-overlap form is 90–130 meV/atom off (9–13 % of E_exch) and systematically low (−28 to −58): the law itself bends there. The missing part is in `T1` (1.04 with it), which needs the dimer Fock operator.
- **Transverse forces and torques** stay at 15–17 % beyond 1.7 Å and about 20 % overall; the exact density gives 10–13 % and 17–21 %.
- **One density for both terms** is a compromise (section 6): the exchange-optimal ten-parameter density has electrostatic errors of 1.5 kcal/mol beyond 2.5 Å unless its moments are constrained separately.
- **Parameters here are oracle fits per monomer geometry.** Whether a network can predict ten numbers per atom from energies and forces alone, and whether training keeps `N`, `b` physical, is untested. The fits show the landscape is ill-conditioned beyond ten parameters per atom.
- **Chemistry.** Two molecule types, H/C/O, closed shell, neutral. Not tested: aromatic π faces, ions, second-row atoms, halogens, hydrogen bonds to nitrogen.
- **Many-body exchange.** The term is pair-additive. Exact frozen exchange has a three-body part (`../pauli`); no trimer was computed here, so the atom-pair and atom-centred conventions of section 5 were not discriminated on a real three-body case.
- **Inside a molecule** the term is defined but untested, and bonded overlaps are orders of magnitude larger than the ones calibrated here.
- **Reference.** RHF/6-31G* Heitler–London exchange. Gaussian basis tails fall too fast, so exponents, λ and α will shift with a larger basis; SAPT exchange differs from the HL value at short range.
- **Gradients tested** are six rigid-body components per dimer, not per-atom forces with relaxing monomer densities.
- **Relaxation** (polarization, charge transfer, 45 meV/atom rms in `../dimerdecomp`) is untouched by all of this.

## 10. Files

| file | content |
|---|---|
| `gen_kern.py`, `kern_gen.py`, `kern.py` | symbolic derivation, generated ladders, contraction, Coulomb, density and potential on points |
| `verify_kern.py`, `verify_kern.out` | quadrature checks |
| `stageq.py` → `cache/q_*.npz` | QM reference at 13 geometries per dimer |
| `fitdens.py` → `cache/f_*.npz` | monomer density fits (16 per monomer) |
| `evalmodels.py` → `cache/models.npz` | atom-pair overlaps of every model at 13 geometries and 8 values of λ; model electrostatics |
| `exactpart.py` → `cache/hirsh.npz` | exact Hirshfeld atom-pair overlaps |
| `orbfit.py` → `cache/o_*.npz` | compact orbital models |
| `exactq.py`, `exactq.out` | exact quantities and kernel scan |
| `analyse.py`, `analyse.out`, `results.json` | all tables (every model, both variants, eight forms) |
| `cost.py`, `cost.out` | timing |
| `v1/` | the discarded first fit, its results and scripts |
| `runq.sh`, `runf.sh`, `runo.sh` | 16-worker launchers (resumable) |

Run order: `gen_kern.py` (needs sympy: molnex venv) → `verify_kern.py` → `runq.sh` → `runf.sh` (three times) → `evalmodels.py` → `exactpart.py` → `runo.sh` → `exactq.py`, `analyse.py`, `cost.py` (all with the QM interpreter).
