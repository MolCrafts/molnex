# Do the derived intermolecular pieces account for the RHF interaction energy of the benchmark dimers? (2026-12-25)

QM data analysis only. No neural network, no potential was trained. RHF/6-31G* (spherical d, as the labels) with pyscf 2.15.1.

## 0. Verdict

- **Only beyond d_min ≈ 2.5 Å (ρ ≳ 1.5) does derived physics describe these dimers at the benchmark's accuracy scale** (remainder 1.3 meV/atom rms against 4–5). There the interaction is point multipoles (l ≤ 2) plus a small induction term, and the largest unexplained part is basis-set superposition error in the labels.
- **Inside 2.5 Å nothing derived is accurate enough, and the benchmark lives there.** On the dev-distribution frames the interaction energy is 134 meV/atom rms; the full monomer-only stack (multipoles + fitted Slater penetration + literature overlap repulsion + distributed induction) leaves 83 meV/atom rms (median 3.8). Even with the *exact* frozen-density electrostatics and exchange supplied, the relaxation remainder is 45 meV/atom rms.
- Per piece:
  - **Electrostatics, far field: good.** Hirshfeld multipoles l ≤ 2 are within 0.06 kcal/mol for ρ ≥ 1.5.
  - **Electrostatics, penetration: partly.** Below 2 Å penetration is essentially the whole electrostatic energy (point multipoles recover ~0 %). One Slater width per chemical role, fitted to monomer potentials only, removes 71–77 % of it at every distance below 2.5 Å; what is left is still 2 kcal/mol rms at 2.0–2.5 Å and 7 at 1.7–2.0 Å. The single compact bump of `swarm/seam` overshoots badly.
  - **Exchange-repulsion: functional form good, universal constants not.** Literature constants are right to ±15 % inside their fitted range (E_exch < 10 kcal/mol) and off by +30 % (density overlap) or −40 % (orbital overlap) on the compressed frames. A one-electron "zS − H" model with the real Fock matrix gives 2.6 × the Heitler–London exchange-repulsion; the missing terms are two-electron.
  - **Relaxation: not described.** Second-order induction from monomer polarizabilities is 8–35 % of the counterpoise-corrected relaxation below 2.5 Å. The rest is charge transfer, exchange-induction and penetration-enhanced polarization.
- **The labels contain BSSE of 0.2–6 kcal/mol** (8.6 meV/atom rms over the sample, 1.7 meV/atom rms even beyond 2.5 Å). No physical model derives this; a learned term must carry it.

## 1. What was computed

**Sample.** Per system, 96 dev frames (one drawn at random from each of 96 equal-count d_min quantile bins, so the dev distance distribution is kept) and 32 stress frames chosen the same way: 256 dimers in total. System 1 is formaldehyde + methanol (10 atoms), system 5 the methanol dimer (12 atoms). The `strong` flag is set on 160 of them. Each dimer uses its own (often strongly distorted) monomer geometries. The closest pair is H···O in 131 dimers, H···H in 101, O···O in 13, C···O in 8, C···H in 3.

**Exact pieces** (`stage1.py`):
- E_int = E(AB) − E(A) − E(B), monomers in their own basis, as in the labels. It reproduces the benchmark `EI` to 3×10⁻⁶ kcal/mol on all 256; all SCFs converged. The counterpoise value was computed for all 256.
- E_elst: Coulomb energy between the two frozen monomer charge distributions (nuclei + RHF density).
- E_HL: RHF energy functional of D = 2C(CᵀSC)⁻¹Cᵀ, C the union of the frozen occupied monomer orbitals. E_exch = E_HL − E_A − E_B − E_elst.
- E_pol+ct = E_int − (E_HL − E_A − E_B). Without counterpoise it also contains the BSSE.
- Exact split E_exch = E_X + T1 + T2, with ΔD = D − D_A − D_B and F⁰ the Fock operator of D_A + D_B:
  - E_X = −¼Tr D_A K[D_B], the exchange integral;
  - T1 = Tr ΔD·F⁰ = 2Tr[(S_occ⁻¹ − 1)F⁰], the one-electron "Tr S⁻¹K" term;
  - T2 = ½Tr ΔD·G[ΔD].
  - Checked: the sum closes to 1×10⁻⁹ kcal/mol.
- Reference induction: each monomer's SCF in the frozen potential of the other, in its own basis, with no exchange (second order by finite differences, and infinite order).

**Monomer-only models** (`monomer.py`, `stage2.py`, `shapes.py`, `analyse.py`):
- Hirshfeld atomic multipoles to l = 6 (free-atom RHF promolecule, the convention of `penetration.py`). The multipole–multipole energy is evaluated exactly for the truncated series; it is symmetric in A↔B to 10⁻¹² and equals the direct charge sum at l = 0.
- Penetration: atom = point multipoles + N_i(δ − g_i), with N_i the Hirshfeld valence population and g_i a unit Slater or compact N = 3 bump. One width per chemical role (7 roles), fitted to the exact near-field potential of 40 independent monomer conformers from the train split (20 to fit, 20 held out). The dimer energy then follows with no further parameter: shape–charge, shape–dipole, shape–quadrupole and shape–shape Coulomb terms.
- Distributed polarizabilities (charge flow + atomic dipole) from coupled-perturbed HF with the Hirshfeld weights as local operators. They sum to the molecular tensor to 10⁻⁴, and that agrees with a finite-field calculation.
- Exchange constants from Söderhjelm, Karlström and Ryde, J. Chem. Phys. 124, 244101 (2006), fitted there at HF/cc-pVTZ on dimers with E_exch < 40 kJ/mol: E_exch = 8.6·S_ρ, 0.92·S², 2.70·S²_en (atomic units).

Unit conversion: 1 kcal/mol per dimer is 4.34 meV/atom (system 1) or 3.61 meV/atom (system 5). The benchmark's best model is at 4–5 meV/atom, about 1–1.3 kcal/mol per dimer. That number is for the total energy, so it is a scale, not a like-for-like target.

## 2. Size of the exact pieces

d_min is the closest intermolecular atom–atom distance. Means in kcal/mol; the last three columns are rms sizes in meV/atom.

**System 1 (formaldehyde + methanol)**

| d_min (Å) | n | E_int | E_elst | E_exch | E_pol+ct | BSSE | E_pol+ct (CP) | rms E_int | rms E_exch | rms E_pol+ct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <1.3 | 6 | 67.1 | −60.9 | 166.8 | −38.7 | 3.2 | −35.5 | 321 | 762 | 179 |
| 1.3–1.5 | 21 | 83.2 | −72.8 | 196.2 | −40.3 | 2.6 | −37.6 | 466 | 1063 | 218 |
| 1.5–1.7 | 23 | 46.6 | −38.8 | 103.9 | −18.5 | 2.1 | −16.4 | 299 | 688 | 134 |
| 1.7–2.0 | 27 | 19.8 | −16.7 | 44.2 | −7.7 | 1.4 | −6.3 | 151 | 330 | 58 |
| 2.0–2.5 | 26 | 7.1 | −4.9 | 14.3 | −2.3 | 1.0 | −1.3 | 58 | 101 | 13 |
| ≥2.5 | 25 | 0.43 | 0.11 | 0.64 | −0.32 | 0.30 | −0.02 | 8.4 | 6.8 | 1.8 |

**System 5 (methanol dimer)**

| d_min (Å) | n | E_int | E_elst | E_exch | E_pol+ct | BSSE | E_pol+ct (CP) | rms E_int | rms E_exch | rms E_pol+ct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <1.3 | 10 | 162.3 | −124.0 | 341.7 | −55.5 | 3.8 | −51.7 | 694 | 1453 | 236 |
| 1.3–1.5 | 22 | 77.4 | −65.6 | 172.4 | −29.4 | 3.2 | −26.2 | 356 | 791 | 137 |
| 1.5–1.7 | 24 | 55.2 | −50.8 | 129.3 | −23.2 | 2.5 | −20.8 | 281 | 681 | 132 |
| 1.7–2.0 | 30 | 15.9 | −11.8 | 33.0 | −5.4 | 1.7 | −3.6 | 100 | 194 | 28 |
| 2.0–2.5 | 22 | 2.7 | −2.1 | 6.4 | −1.7 | 1.0 | −0.7 | 22 | 39 | 7.8 |
| ≥2.5 | 20 | −0.15 | −0.07 | 0.27 | −0.35 | 0.31 | −0.05 | 5.0 | 1.9 | 1.8 |

- These dimers are compressed far up the repulsive wall: half the dev frames have d_min < 1.95 Å. E_int is a difference of terms two to three times larger than itself (E_exch against E_elst + E_pol+ct).
- d_min sorts the energies poorly: at d_min ≈ 1.7 Å, E_int runs from 5 to 57 kcal/mol depending on which atoms touch. The benchmark's ρ sorts them better; ρ-binned versions of every table are in `tables.md`.
- Beyond 2.5 Å the uncorrected relaxation (−0.3 kcal/mol) is almost entirely BSSE; the counterpoise-corrected value is −0.02 to −0.05.

## 3. Model tests

Errors are model − exact, as mean / rms in kcal/mol, both systems together.

### 3a. Electrostatics

| d_min (Å) | n | rms E_elst | l ≤ 0 | l ≤ 1 | l ≤ 2 | l ≤ 4 | l ≤ 6 | l ≤ 2 + Slater | l ≤ 4 + Slater | l ≤ 2 + bump |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <1.3 | 16 | 122.3 | 100 / 122 | 99 / 122 | 99 / 122 | 99 / 123 | 98 / 122 | 20.6 / 28.7 | 19.3 / 28.5 | −129 / 185 |
| 1.3–1.5 | 43 | 87.6 | 69 / 88 | 68 / 89 | 68 / 89 | 68 / 88 | 68 / 88 | 15.3 / 23.5 | 16.3 / 27.3 | −74 / 108 |
| 1.5–1.7 | 47 | 68.9 | 45 / 69 | 46 / 72 | 46 / 73 | 47 / 74 | 47 / 74 | 9.9 / 19.3 | 13.4 / 28.2 | −41 / 74 |
| 1.7–2.0 | 57 | 24.1 | 14.0 / 24.1 | 14.1 / 25.3 | 14.5 / 26.3 | 14.6 / 26.6 | 14.6 / 26.6 | 2.8 / 7.0 | 4.2 / 11.0 | −6.0 / 17.4 |
| 2.0–2.5 | 48 | 6.5 | 3.7 / 6.5 | 3.7 / 6.9 | 3.7 / 6.9 | 3.7 / 6.8 | 3.7 / 6.8 | 0.02 / 1.97 | 0.56 / 2.71 | 0.47 / 2.34 |
| ≥2.5 | 45 | 1.09 | 0.02 / 0.78 | 0.10 / 0.32 | 0.11 / 0.30 | 0.11 / 0.32 | 0.11 / 0.32 | −0.07 / 0.19 | −0.04 / 0.11 | 0.10 / 0.25 |

- **Below 2 Å the point-multipole energy is noise.** Its error equals the electrostatic energy itself, and raising the rank from 0 to 6 changes nothing. Penetration is the electrostatics here.
- **Multipoles work only at separation.** For ρ ≥ 1.5 the rms error is 0.72 (charges), 0.19 (l ≤ 1), 0.06 (l ≤ 2), 0.05 (l ≤ 4) kcal/mol. Hirshfeld charges alone are not enough; l ≤ 2 is.
- **Slater shapes fitted to monomer potentials remove 71–77 % of the penetration error** in every bin below 2.5 Å (122 → 29, 89 → 24, 73 → 19, 26 → 7.0, 6.9 → 2.0 kcal/mol rms). The residual is systematically positive (model not attractive enough) and is still ~8 meV/atom at 2.0–2.5 Å and ~28 at 1.7–2.0 Å.
- Fitted Slater exponents (bohr⁻¹, l ≤ 2 variant): C(H2CO) 2.01, O(H2CO) 2.65, H(H2CO) 2.61, C(MeOH) 1.83, O(MeOH) 2.58, H(methyl) 3.21, H(hydroxyl) 3.01.
- **Variants that did worse:**
  - The single compact N = 3 bump per atom fits the monomer potential worse (held-out rms at 1.2–1.6 Å from the nearest atom: 5.7 against 2.9 kcal/mol/e for Slater, from 10.7 unfitted) and overshoots the dimer energy by more than the original error. One bump holding all valence electrons has no tail and too much mid-range charge.
  - Letting N float per role as well (14 parameters) fits the potential equally well but gives unphysical populations (18.6 e on a methyl H) and a worse dimer energy (rms 41 against 15 kcal/mol overall).
  - Dropping the shape–quadrupole term changes little (15.6 against 15.0 overall).
- A good monomer potential fit does not guarantee the shape–shape overlap term; that term is what the dimer test adds.

### 3b. Exchange-repulsion

**Exact split** (means, kcal/mol)

| d_min (Å) | E_exch | E_X | T1 (one-electron) | T2 | T1 beyond 2nd order in S |
|---|---:|---:|---:|---:|---:|
| <1.3 | 276.1 | −239.4 | 630.2 | −114.7 | 125.9 |
| 1.3–1.5 | 184.0 | −168.7 | 431.8 | −79.0 | 70.1 |
| 1.5–1.7 | 116.9 | −108.9 | 276.0 | −50.2 | 43.1 |
| 1.7–2.0 | 38.3 | −40.4 | 96.6 | −18.0 | 8.6 |
| 2.0–2.5 | 10.7 | −12.6 | 28.5 | −5.2 | 1.0 |
| ≥2.5 | 0.48 | −0.58 | 1.26 | −0.20 | 0.01 |

- **The one-electron orbital-overlap term is 2.6 × the Heitler–London exchange-repulsion** (T1/E_exch median 2.57, 5–95 %: 2.27–2.88, over the 215 dimers with E_exch > 0.5 kcal/mol). The two-electron terms cancel the excess: E_X/E_exch = −1.12 (−1.35 to −0.86) and T2/E_exch = −0.46 (−0.53 to −0.38).
- So "closed-shell repulsion is exact with no extra term in the zS − H form" (SYNTHESIS §8/§9) holds for a one-electron model Hamiltonian, not for RHF. With the true Fock matrix the effective Wolfsberg–Helmholz constant is K = 2.07 (1.91–2.27), and that model returns T1, not E_exch.
- The ratios are stable, so a one-electron model can absorb the two-electron part into an effective constant: the K that reproduces E_exch is 1.40 (1.32–1.46). That K is a number taken from these dimers, not a derived one.
- Terms beyond second order in the orbital overlap are 0.4 % of T1 for E_exch < 10 kcal/mol, 2.5 % for 10–50, 11 % above 50, and reach 22 % at the 95th percentile.

**Model errors** (mean / rms, kcal/mol)

| d_min (Å) | rms E_exch | 8.6·S_ρ | 0.92·S² | 2.70·S²_en | WH, K = 1.75 | T1 + E_X | WH, K = 1.40 † | K·S_ρ^α † | pairwise, role types † |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <1.3 | 336 | 85 / 115 | −136 / 180 | −135 / 175 | 187 / 220 | 115 / 136 | −29 / 45 | −18 / 32 | 15 / 41 |
| 1.3–1.5 | 232 | 53 / 74 | −82 / 112 | −83 / 112 | 130 / 158 | 79 / 97 | −16 / 26 | −9.7 / 16.9 | −6.1 / 31.0 |
| 1.5–1.7 | 174 | 40 / 69 | −51 / 88 | −53 / 90 | 82 / 113 | 50 / 72 | −11 / 23 | −0.5 / 6.6 | −4.0 / 19.1 |
| 1.7–2.0 | 65 | 11.5 / 23.0 | −12.2 / 25.9 | −14.1 / 29.4 | 30 / 45 | 18.0 / 29.8 | −2.1 / 7.1 | 1.6 / 3.5 | −4.9 / 13.5 |
| 2.0–2.5 | 18.5 | 2.5 / 5.1 | −2.0 / 4.5 | −2.7 / 6.0 | 9.8 / 15.7 | 5.2 / 9.1 | 0.2 / 1.2 | 0.9 / 1.7 | −0.7 / 5.1 |
| ≥2.5 | 1.2 | 0.01 / 0.14 | −0.05 / 0.17 | −0.10 / 0.24 | 0.44 / 1.16 | 0.20 / 0.57 | 0.01 / 0.10 | 0.04 / 0.14 | 0.05 / 0.12 |

† Fitted to dimer E_exch; diagnostic only, not a monomer-only model.

- **Literature constants hold only in their fitted range.** For E_exch < 10 kcal/mol: 8.6·S_ρ is −3 % ± 14 %, 0.92·S² is −2 % ± 17 %. For E_exch > 50 kcal/mol: +30 % ± 9 % and −40 % ± 9 %. The opposite signs match what the source paper found for He₂ at short range.
- **The density-overlap form itself is good.** Refitted on these dimers, E_exch = 5.13 Eh · S_ρ^0.926 has a scatter of a factor 1.11 over five decades (two parameters, both systems). The same for S² is a factor 1.20 (1.675 Eh · (S²)^1.087).
- **Isotropic atom–atom pair sums are worse than either overlap.** Σ A exp(−b r) with role-typed pairs (20–24 parameters per system, fitted on 400 extra train dimers per system) leaves a 13 % relative rms error on the 256 analysed dimers, about the same in every distance bin (train error 12–13 %, so it is not overfitting). Element-typed pairs give 17–19 % on the fit set.
- That 13 % is the estimate asked for of what an isotropic pairwise form cannot represent. It mixes atomic anisotropy, monomer-distortion dependence and genuine multi-atom terms; this analysis cannot separate them. The orbital-level bound on higher-than-pairwise overlap terms is the "beyond 2nd order" column above.

### 3c. Relaxation

Means in kcal/mol.

| d_min (Å) | E_pol+ct | E_pol+ct (CP) | induction, exact partner field, no exchange (2nd order) | same, infinite order | distributed α, exact field | distributed α, l ≤ 2 field | molecular α, l ≤ 2 field |
|---|---:|---:|---:|---:|---:|---:|---:|
| <1.3 | −49.2 | −45.7 | −41.2 | −62.2 | −3.0 | −4.1 | −5.4 |
| 1.3–1.5 | −34.7 | −31.8 | −24.5 | −35.9 | −2.4 | −2.5 | −3.4 |
| 1.5–1.7 | −20.9 | −18.6 | −14.1 | −19.5 | −1.3 | −1.6 | −1.8 |
| 1.7–2.0 | −6.5 | −4.9 | −2.6 | −3.1 | −0.81 | −0.83 | −0.76 |
| 2.0–2.5 | −2.0 | −1.0 | −0.42 | −0.43 | −0.35 | −0.34 | −0.37 |
| ≥2.5 | −0.34 | −0.03 | −0.08 | −0.08 | −0.07 | −0.07 | −0.07 |

- **Where the multipole picture holds, the polarizability model is right.** Beyond 2.5 Å the distributed model matches the exact no-exchange response to 0.01 kcal/mol rms (response size 0.11).
- **Classical induction is a minor part of the relaxation below 2.5 Å:** 34 % of the counterpoise-corrected value at 2.0–2.5 Å, 17 % at 1.7–2.0 Å, 8–9 % below 1.7 Å. Using it instead of nothing lowers the rms error only from 1.61 to 1.27 (2.0–2.5 Å) and from 9.4 to 8.5 kcal/mol (1.7–2.0 Å).
- The gap has two parts. The exact response to the partner's true (penetrating) potential is 3–14 × the local dipole-expansion model below 2 Å, so the first-order Taylor expansion per atom fails. And even that exact response differs from E_pol+ct, by charge transfer and exchange-induction. The no-exchange reference is itself unphysical at short range (electrons polarize into the unscreened partner), so the split between those two is not quantitative.
- Without counterpoise, the model's error beyond 2.5 Å is the BSSE: 0.36 kcal/mol rms against 0.13 with it.

## 4. Remainder for a learned short-range term

rms in meV/atom, both systems. "Induction" is the distributed-α model with the l ≤ 2 field; "penetration" is the l ≤ 2 Slater model.

| d_min (Å) | n | E_int | A: − multipoles | B: A − penetration | C: B − 0.92·S² | D: C − induction | E: exact E_elst and E_exch, − induction | BSSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <1.3 | 16 | 583 | 581 | 945 | 386 | 398 | 201 | 14.6 |
| 1.3–1.5 | 43 | 413 | 409 | 686 | 224 | 232 | 171 | 12.6 |
| 1.5–1.7 | 47 | 290 | 277 | 494 | 155 | 162 | 126 | 9.9 |
| 1.7–2.0 | 57 | 127 | 117 | 200 | 42 | 45 | 41 | 7.0 |
| 2.0–2.5 | 48 | 45 | 40 | 67 | 10.5 | 11.2 | 9.5 | 4.8 |
| ≥2.5 | 45 | 7.1 | 3.0 | 4.9 | 1.4 | 1.3 | 1.4 | 1.7 |

**Dev frames only (192, the benchmark's own distance distribution)**

| | E_int | A | B | C | D | E | BSSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| rms, meV/atom | 133.7 | 133.5 | 222.9 | 79.5 | 82.7 | 45.3 | 5.9 |
| rms, kcal/mol | 35.1 | 34.9 | 58.2 | 21.4 | 22.2 | 11.5 | 1.5 |
| median abs, meV/atom | 16.7 | 14.2 | 22.5 | 4.6 | 3.8 | 6.4 | 3.8 |

- **The remainder is at the benchmark scale only beyond 2.5 Å** (1.3 meV/atom). At 2.0–2.5 Å it is about 11 meV/atom, at 1.7–2.0 Å about 45, and hundreds below.
- **Subtracting point multipoles does nothing** for the learned target (134 → 134 meV/atom rms on dev). Adding penetration alone makes the target *larger* (223), because it removes an attraction that cancels the repulsion. The pieces only help as a set.
- **The full monomer-only stack cuts the rms target by 1.6 ×** (134 → 83 meV/atom) and the median by 4 × (16.7 → 3.8). The typical dev dimer is brought to the benchmark scale; the compressed ones are not, and they set the rms.
- **Part of the model stack's result is error cancellation.** With exact E_elst and E_exch the median remainder is larger (6.4 against 3.8 meV/atom): 0.92·S² under-repels at short range and that offsets the missing relaxation. The individual pieces of a fitted model would not be the physical ones.
- **Induction adds nothing measurable** to the target (C → D).
- BSSE alone is 5.9 meV/atom rms on dev, median 3.8: as large as the best model's error and as large as the stack's median remainder.

## 5. Approximations and limits

- **Basis.** 6-31G* throughout, because the labels are. Absolute sizes (BSSE, charge transfer, penetration, polarizabilities) are those of this basis. The literature exchange constants were fitted at HF/cc-pVTZ.
- **BSSE.** E_pol+ct without counterpoise includes it. The counterpoise value depends on the Boys–Bernardi convention, and in a basis this small BSSE and charge transfer cannot be separated cleanly.
- **Partition.** Multipoles, populations and distributed polarizabilities are Hirshfeld quantities. "Penetration" is exact E_elst minus the truncated multipole sum; it is nearly independent of rank here (l ≤ 2 to 6 agree), but another partition (DMA, ISA) would give different numbers at low rank.
- **Frozen-density reference.** E_HL uses frozen monomer orbitals in monomer basis sets; this is the Heitler–London/Morokuma first-order definition, not SAPT.
- **Induction model.** Second order only, no mutual iteration, no damping.
- **Penetration model.** Spherical shapes only; multipoles of rank ≥ 1 are left as points; shape × multipole terms stop at the quadrupole.
- **Statistics.** 6–57 dimers per bin and system; the short-distance bins are small. rms values are dominated by a few very compressed frames, which is why medians are given for dev.
- **Not done.** Forces were not analysed. No ALMO-type separation of polarization from charge transfer. Only two chemical systems.
- **Process note.** I stopped my first batch of workers with `pkill -f stage1.py`, a name match rather than process ids. The only `stage1.py` under `benchmarks/` is this directory's, and I found no sign that anything else was stopped.

## 6. Files

All under `/mdata/lijichen/molcrafts/molnex/benchmarks/dimer/theory/swarm/dimerdecomp/`.

| File | Content |
|---|---|
| `report.md` | this report |
| `tables.md` | every table, binned by d_min and by ρ, per system where relevant |
| `records.json` | per-dimer values behind the tables |
| `shapes.json` | fitted penetration shapes and their held-out potential errors |
| `common.py`, `stage1.py`, `stage1b.py`, `stage2.py`, `monomer.py`, `shapes.py`, `analyse.py`, `extra.py` | code; resumable, results cached in `cache/` |
| `test_monomer.py`, `quick.py` | checks (multipole energy, polarizability sum rule, label reproduction) |
| `logs/` | raw outputs, including `extra.log` for the ratios quoted in 3b |

Run order: `run1.sh`, `run2.sh`, `run1b.sh 400`, `shapes.py data`, `shapes.py fit`, `analyse.py`, `extra.py` (interpreter: `/mdata/lijichen/molcrafts/corpora/runtime/qm-venv/bin/python -IB`).

Source for the exchange constants: [Söderhjelm, Karlström, Ryde, J. Chem. Phys. 124, 244101 (2006)](https://lup.lub.lu.se/search/files/135493608/86_exrep.pdf).
