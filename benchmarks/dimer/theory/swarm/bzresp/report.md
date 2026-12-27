# Electrostatic coupling and response of the BZ (cavity) functional with sp blocks

Scope: numpy/scipy linear algebra on the toy sp tight-binding models of `swarm/response` (plus the toy water dimer of `swarm/pauli`). No training, no QM data.
Files here: `lib.py` (matrix BZ, reverse-mode on-site gradient, SCC layer), `t0`–`t6` scripts with matching `.out` files (`t2b`, `t3` take a part letter as argument). Each run is under 5 min on one thread (`t2a` 3 min 12 s; `t3_scf.py B` is the slowest, about 4 min, not timed exactly).

## 0. Verdict

- **Yes for saturated and lone-pair systems, from T = 1; no at T = 0; not yet for conjugated chains.**
- T = 0 (closed-form square-root closure) is unusable as a response model for sigma frameworks. Propane-like: polarisability along the chain −1.6 Å³ (exact +1.35), particle-number error 0.02–0.06 e, energy not concave, SCC Newton does not converge. It is still exact for HF-like and water-like.
- T = 1 removes the three pinch failures on the small molecules (O charge sign, charges, dipoles, polarisabilities exact for HF-, water-, ethylene-, propane-like). On long alkanes it leaves a cubic leak with the wrong sign (C12: 3.29 vs 5.49 Å³; C24: −7.9 vs 11.0).
- T = 2 is the first usable depth: alkanes to C24 within 2.3 %, ethers and alcohols within 0.5 %, spurious charge 3e-6 e between separated molecules, concavity violated by less than 1e-6 e/eV. The cubic leak is still there with a prefactor about 75 times smaller than at T = 1; T = 3 gives another factor of about 40.
- Conjugated (dimerised) chain: with the homogeneous closure the response is metallic until T reaches about half the chain length. At T = 2 the 24-site chain has alpha 6900 Å³ against 679 exact, the same class of error as the pinch (8990). Only the alternation-aware closure of `swarm/deloc` fixes it (676 at T = 4), and that closure exists only in the scalar code.
- The insulating plateau is a property of the closure, not of T. No single closure passed everything (section 6).
- Hydrogen-bond charge transfer is captured once loop terms across the two molecules are included; the tree part alone is 2.2 times too repulsive (section 5).

## 1. Construction used

- Messages g_{i→j}(iy) = [iy − D_i − Σ_{k≠j} h_ik g_{k→i} h_ki]⁻¹, 4×4 for C/O/F and 1×1 for H; 96 frequency nodes.
- Start: matrix version of the deloc closure, g = (a − B g B)⁻¹ with B = (Σ_{k≠j} h_ik h_ki)^{1/2}, solved by decimation; it reduces to the scalar square root for one orbital (checked to 3e-14). Then T synchronous sweeps.
- Energy: Bethe form with log det site and bond terms. All response models here are trees, so no loop term is needed except in section 5.
- Two on-site density matrices:
  - **PE** = ½ dE_T/dV_i, the total derivative, by a hand-written reverse pass through the sweeps and the closure (checked against finite differences to 1e-9; cost about one extra energy evaluation).
  - **PG** = ½ + (1/π)∫dy Re G_ii(iy), the local Green's function built from incoming messages.
- Chemical potential: fixed, at the exact mid-gap of the bare model, unless stated.

## 2. Task 1 — populations and on-site blocks

**One-sided exactness (new, proven in one line, checked).** The dependence of the Bethe energy on g_{j→i} cancels between site i and bond (ij) whenever g_{i→j} is consistent with the other messages into i. So E_T and PE are exact once one direction per bond is converged: T ≥ floor((L−1)/2), L = graph diameter in bonds. PG needs both directions: T ≥ L−1.

| molecule | L | first exact T for E and PE | first exact T for PG |
|---|---|---|---|
| HF-like | 1 | 0 | 0 |
| water-like | 2 | 0 | 1 |
| ethylene-like | 3 | 1 | 2 |
| propane-like | 4 | 1 | 3 |
| butane-like | 5 | 2 | 4 |
| octane-like | 9 | 4 | 6 |

**PE and PG are different at finite T**, at first order in the message error. PE is the one that must enter the Coulomb energy.

Octane-like, bare, errors against exact (max over atoms):

| | E error (eV) | N error (e) | charge (e) | atomic dipole (e·Å) | 2·P_pp |
|---|---|---|---|---|---|
| pinch | −11.87 | 0 | 0.037 | 0.010 | 0.083 |
| T=0 PE | +1.290 | +0.049 | 0.0106 | 0.0011 | 0.0064 |
| T=0 PG | same E | −0.017 | 0.0030 | 0.0006 | 0.0006 |
| T=1 PE | +0.0084 | +0.0007 | 0.0002 | 0.0001 | 0.0002 |
| T=1 PG | same E | +0.0103 | 0.0008 | 0.0004 | 0.0003 |
| T=2 PE | +0.0001 | <5e-5 | <5e-5 | <5e-5 | <5e-5 |
| T=2 PG | same E | +0.0002 | 0.0001 | <5e-5 | 0.0001 |

- Static charges from PG are better than PE at T = 0 and worse from T = 1. The response of PG is far worse: octane alpha_zz at T = 1 is 22.6 Å³ from PG, 3.02 from PE, 3.66 exact.
- With PG charges the SCC energy loses the envelope property: hexane-like, T = 1, dE/dF differs from −dipole by 0.074 e·Å and the force from the frozen-charge force by 2e-4 eV/Å. With PE both agree to 1e-9 and 2e-7 (finite-difference noise) at every T.
- All eigenvalues of PE and PG were inside [0, 1] in every case tested (PG is guaranteed; PE is only observed).
- Water-like oxygen charge: exact −0.144, pinch +0.019, BZ −0.144 at every T.

## 3. Task 2 — response

Small molecules, bare (SCC values in `t2a_molecules.out` show the same pattern). alpha in Å³ (xx, yy, zz):

| | exact | pinch | BZ T=0 | BZ T=1 |
|---|---|---|---|---|
| HF-like alpha | 0.033 0.033 0.250 | 0.024 0.024 0.517 | exact | exact |
| water-like q(O) | −0.144 | +0.019 | exact | exact |
| water-like alpha | 0.426 0.089 0.192 | 1.124 0.073 0.559 | exact | exact |
| ethylene-like alpha | 0.777 0.430 4.283 | 4.04 1.76 11.73 | 0.806 0.433 4.244 | exact |
| propane-like alpha | 1.323 1.363 1.351 | 9.1 5.7 28.2 | 1.345 1.395 **−1.621** | exact |
| propane-like alpha, SCC | 1.123 1.151 1.198 | 5.3 4.2 10.0 | 12.5 1.2 24.1 | exact |

Water-like charge-flow and on-site parts, and the non-linear response of HF- and water-like up to 5 V/Å, are exact at T = 0.

Alkanes, bare, alpha_zz along the chain (Å³):

| n | exact | pinch | T=0 | T=1 | T=2 | T=3 | T=1 from PG |
|---|---|---|---|---|---|---|---|
| 4 | 1.820 | 61.9 | −2.09 | 1.811 | 1.820 | 1.820 | 3.17 |
| 8 | 3.657 | 438.6 | −26.9 | 3.023 | 3.644 | 3.657 | 22.6 |
| 12 | 5.494 | 1419 | −115 | 3.294 | 5.456 | 5.493 | 80.4 |
| 16 | 7.331 | | | 2.152 | 7.251 | 7.329 | |
| 24 | 11.006 | | | −7.949 | 10.753 | 10.999 | |

- The error at fixed T grows roughly as n³ (T = 2: −0.013, −0.038, −0.080, −0.252 for n = 8, 12, 16, 24). Its source is a small negative local compressibility: Σ_j χ_ij ≠ 0. Extrapolated, T = 2 is about 10 % low at C48.
- Isotropic values are better (C12: 4.69, 5.41, 5.42 for T = 1, 2, 3; exact 5.42).

Lone pairs in molecules that are not exact at small T (O inserted in the alkane toy), bare:

| | exact | pinch | T=1 | T=2 |
|---|---|---|---|---|
| dipropyl-ether-like q(O) | −0.146 | +0.559 | −0.147 | −0.146 |
| dipropyl-ether-like alpha_zz | 3.761 | 299 | 2.948 | 3.765 |
| octanol-like q(O) | −0.156 | +0.489 | −0.156 | −0.156 |
| octanol-like alpha_zz | 4.531 | 649 | 5.112 | 4.547 |
| octanol-like alpha_zz, SCC | 4.249 | 81.4 | 4.858 | 4.268 |

O atomic dipole and p occupations agree with exact to three decimals from T = 1; T = 2 polarisabilities are within 0.5 %. On-site polarisation is not too soft any more.

Dimerised one-orbital chain (t = −3.0/−2.4 eV), bare, alpha_zz (Å³):

| n | exact | pinch | hom T=0 | hom T=2 | hom T=4 | hom T=8 | alt T=0 | alt T=2 | alt T=4 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 91.5 | 357.5 | 388.5 | 169.7 | 91.5 | 91.5 | 67.7 | 90.7 | 91.5 |
| 12 | 206.0 | 1173 | 1447 | 669.1 | 303.3 | 206.0 | 126.6 | 206.2 | 205.8 |
| 16 | 349.3 | 2726 | 3615 | 1779 | 776.6 | 349.3 | 185.5 | 341.6 | 350.3 |
| 24 | 679.1 | 8988 | 12883 | 6900 | 3023 | 862.0 | 303.3 | 612.3 | 676.0 |
| exponent | 1.64 | 2.94 | 3.13 | 3.34 | 3.35 | 2.23 | 1.21 | 1.44 | 1.62 |

- "hom" is the matrix code of this directory; "alt" is the scalar alternation-aware closure of `swarm/deloc`. SCC rows show the same (n = 24: exact 430, pinch 1001, hom T = 2 1832, hom T = 8 602).
- Compressibility per atom at mid-gap, n = 24: 0.107, 0.084, 0.060, 0.024, 0.0023 for hom T = 0, 1, 2, 4, 8 (pinch 0.266, exact 0). The alt closure gives 0 at every T.

Separated molecules, no hopping between them, one fixed mu in the common gap, bare:

| pair, R | charge on A: pinch | T=0 | T=1 | T=2 | alpha_RR: exact | pinch | T=0 | T=1 | T=2 |
|---|---|---|---|---|---|---|---|---|---|
| water + HF, 50 Å | +0.155 | 0 | 0 | 0 | 0.442 | 2851 | 0.442 | 0.442 | 0.442 |
| hexane + ethylene, 10 Å | −0.453 | −0.091 | −0.0007 | −3e-6 | 7.022 | 1237 | 37.5 | 7.198 | 7.022 |
| hexane + ethylene, 50 Å | −0.453 | −0.091 | −0.0007 | −3e-6 | 7.022 | 26010 | 711 | 11.49 | 7.040 |
| hexane + ethylene, 200 Å | −0.453 | −0.091 | −0.0007 | −3e-6 | 7.022 | 413028 | 11221 | 78.5 | 7.317 |

- With fixed mu the BZ "charge on A" is a particle-number error of fragment A, not a transfer; the energy is additive over fragments.
- alpha_RR still grows as 14.4·κ_T·(R/2)² with the fragment compressibility κ_T: 7e-2, 5e-4, 2e-6 e/eV for hexane-like at T = 0, 1, 2. It is bounded only when κ_T = 0, i.e. when the fragment is exact at that T (water + HF at T = 0).
- With SCC (R = 50): pinch 2522, T = 1 9.72, T = 2 5.237, exact 5.218.

## 4. Task 3 — self-consistent Coulomb coupling

Functional used: E(dn) = E_band[V_ext + J dn] − (J dn)·n_val − ½ dn·J·dn, J the Gaussian-charge matrix with self-energy; stationary at dn = n(PE) − n_val.

Concavity of E_T in the on-site potentials (largest eigenvalue of the Hessian, e/eV; concave means ≤ 0), at V = 0 and at random symmetric on-site blocks of 0.5 eV:

| | T=0 | T=1 | T=2 |
|---|---|---|---|
| water-like | 0 / 0 | 0 / 0 | 0 / 0 |
| ethylene-like | −0.001 / **+0.070** | 0 / 0 | 0 / 0 |
| propane-like | **+0.009 / +0.099** | 0 / 0 | 0 / 0 |
| hexane-like | **+0.006 / +0.22** | +4e-5 / +3e-4 | <1e-8 / +1e-7 |
| pi chain 12 | −0.050 / −0.049 | −0.036 / −0.036 | −0.026 / −0.026 |

- T = 0 is not concave, and with the Coulomb matrix the largest eigenvalue of χJ reaches 2–3 at perturbed potentials (it must stay below 1). The coupled problem is ill-posed: propane-like SCC did not converge from any of 6 starts.
- T = 1: violation 4e-5 e/eV, χJ at most 0.03. T = 2: at most 3e-4 in χJ. The coupled Hessian J χ J − J stays negative definite, with the same softest eigenvalue as exact (−0.108 eV for hexane-like).
- Uniqueness: for T ≥ 1 every converged Newton run (zero start and 5 random starts of 0.3 e) reached the same solution to 1e-12. A few random starts of the fixed-mu runs did not converge in 30 undamped steps, also for cases where BZ equals exact; I did not analyse them (likely mu leaving the gap). No second solution was found.
- Solver: one Newton step from dn = 0 gives the energy to 1e-9–1e-7 eV and charges to 1e-7–1e-4 e; two steps with a fresh Jacobian reach 1e-10 e. Reusing the zero-field Jacobian costs one more step. Recommendation: **1 Newton step for energies, 2 for charges and dipoles**, in a field of 0.5 V/Å too.
- Envelope and forces: exact with PE at every T (section 2). No response term is needed.

## 5. Task 4 — chemical potential

N_T(mu) − N across the exact gap (x = position in the gap), sqrt closure:

| | T | x=0.1 | x=0.25 | x=0.5 | x=0.75 | x=0.9 | E spread over the gap (eV) |
|---|---|---|---|---|---|---|---|
| dodecane-like | 0 | −1.21 | −0.63 | +0.065 | +0.68 | +1.25 | 4.9 |
| | 1 | −0.041 | −0.008 | +0.0011 | +0.009 | +0.036 | 0.081 |
| | 2 | −0.0022 | −0.0002 | <1e-4 | +0.0003 | +0.0030 | 0.0036 |
| | 3 | −0.0001 | 0 | 0 | 0 | +0.0003 | 0.0002 |
| pi chain 24 | 0 | −1.64 | −1.02 | 0 | +1.02 | +1.64 | 0.52 |
| | 2 | −0.98 | −0.58 | 0 | +0.58 | +0.98 | 0.30 |

- **Fixed mu** in the common gap is the right policy for T ≥ 1 in saturated systems: additive energy, no transfer, particle-number error about 1e-3 e (T = 1), 2e-5 e (T = 2) per C12 near mid-gap. The error grows toward the band edges and with molecule size.
- **Canonical mu is ill-conditioned** exactly where BZ works: N_T(mu) is flat, and locally non-monotonic (negative compressibility −8e-4 e/eV at T = 1), so the root is arbitrary or absent. The root-finder returned gap-edge values or failed in several cases. I do not recommend it.
- **Cheap rule from the messages** ("balance point"): solve Σ_i Tr Re G_ii(i·y_b; mu) = 0 at one frequency node (y_b = 0.05 eV). For an exact Hamiltonian this is the unique maximum of Σ_n log|ε_n − mu| in the gap. It costs about 1/96 of an energy evaluation per iterate. It lands at x = 0.42–0.54 of the gap for every sigma molecule and every T tested, and in the common gap of hexane + ethylene and dodecane + hexane.
  - Size-consistency error with this rule: 0.07 meV at T = 1 and 0.001 meV at T = 2 (hexane + ethylene), against −141 meV and 0.45 e transferred for the pinch.
  - It failed (no root) when one fragment is still metallic at that T (hexane + shifted pi chain).
- Conjugated chains with the homogeneous closure have no plateau at small T: any offset of mu from the symmetric point produces charge of order 0.1–1 e. Particle number is then only right by symmetry.
- Unsolved: a non-neutral error of 1e-5–1e-3 e per molecule feeds a monopole into the long-range Coulomb sum. I did not test a correction.

## 6. Closure dependence (`t6_closure.out`, `t4_mu.out` part C)

| closure | plateau (integer N in the gap) | alkane C24 alpha_zz, T=1 / 2 / 3 (exact 11.006) | pi chain |
|---|---|---|---|
| sqrt (metallic) | approximate, improves about 50× per sweep | −7.95 / 10.75 / 11.00 | N³ law until T ≈ n/2 |
| bare (finite truncated trees) | exact for T ≥ 1 when mu is in every cluster gap | 13.83 / 11.12 / 11.01 | fails: levels at mu, alpha 1e5 |
| alternation-aware (scalar only) | exact for the dimerised chain | not available for sp blocks | 303 / 612 / 676 at T = 0 / 2 / 4 (exact 679) |

- The bare start keeps the linear law (error linear in n: +17–26 %, +0.4–1.0 %, ≤ 0.02 % of alpha at T = 1, 2, 3 for C8–C24) and gives zero spurious charge and a bounded alpha_RR at T = 2. Its energies are worse at T = 1 (−0.37 eV for C24 against +0.036).
- It is fragile: hexane + ethylene at T = 1 with mu near the carbon p level gives the wrong integer (6 e) and a nonsense alpha_RR; at T = 2 it is correct.
- A matrix-valued gap-aware closure for sp blocks does not exist yet. This is the main missing piece.

## 7. Task 5 — hydrogen-bond charge transfer (`t5_hbond.out`)

Toy water dimer of `swarm/pauli`, exact Löwdin Hamiltonian as input, atoms as blocks; in this basis every pair of the 6 atoms is coupled. Energies eV per spin; dN = electrons gained by the proton donor (Löwdin populations).

| | E_int 2.5 Å | E_int 2.8 Å | dN 2.5 Å | dN 2.8 Å |
|---|---|---|---|---|
| exact | +0.0706 | +0.0242 | +0.0422 | +0.0148 |
| pinch | +0.1141 | +0.0411 | −0.0823 | −0.0305 |
| ppx | +0.1702 | +0.0684 | −0.0419 | −0.0218 |
| hub | +0.0648 | +0.0237 | −0.0095 | −0.0072 |
| BZ tree only, T=2 | +0.1585 | +0.0527 | +0.0283 | +0.0096 |
| BZ tree + loops inside each molecule, T=2 | +0.1696 | +0.0572 | +0.0284 | +0.0095 |
| BZ + triangles, T=1 | +0.1024 | +0.0379 | +0.0452 | +0.0128 |
| BZ + triangles, T=2 | +0.0870 | +0.0317 | +0.0447 | +0.0157 |
| BZ + triangles and 4-cycles, T=2 | +0.0685 | +0.0241 | +0.0433 | +0.0151 |
| BZ + full determinant, T=0 | −0.0712 | −0.0588 | −0.0615 | −0.0354 |
| BZ + full determinant, T=1 | +0.0855 | +0.0305 | +0.0458 | +0.0130 |
| BZ + full determinant, T=2 | +0.0691 | +0.0239 | +0.0434 | +0.0152 |
| BZ + full determinant, T=3 | +0.0707 | +0.0242 | +0.0422 | +0.0149 |
| BZ + full determinant, converged | +0.0706 | +0.0242 | +0.0422 | +0.0148 |

- The matrix-valued loop determinant identity holds on this dense graph (converged: exact energy and charge).
- The tree part alone gets the direction and 65 % of the transferred charge, which no earlier local functional did, but its energy is 2.2 times too repulsive, the same size of error as ppx.
- The missing part is the loops that cross between the molecules. Triangle terms (three-centre, local) bring the energy to +23–31 % and the charge to +3–6 % at T = 2; adding 4-cycles brings both within 3 %.
- T = 0 has the wrong sign for both. T ≥ 1 is needed here too; T = 2 with the determinant is within 3 %.
- Not tested: the zS − H form without exact Löwdin input, and whether the triangle set stays adequate in a condensed phase.

## 8. What remains broken

1. T = 0 with sp blocks: negative polarisabilities, non-concave, SCC ill-posed. The closed-form zero-sweep version cannot carry electrostatics.
2. Conjugated chains: no sp-block closure gives the insulating response at small T.
3. A cubic polarisability leak at any fixed T with the metallic closure (small from T = 2, not zero).
4. Particle number: no exact, local, conditioned rule. Fixed mu plus the balance point works for saturated molecules only.
5. Concavity is lost in principle; at T ≥ 1 the violation was at most 3e-4 e/eV here, but there is no bound.
6. Only trees were tested for response; rings in a field, charged species and periodic systems were not.
