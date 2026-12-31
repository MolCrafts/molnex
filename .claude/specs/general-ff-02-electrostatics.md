# general-ff-02: general electrostatics, exported at a chosen complexity

| Field | Value |
|---|---|
| Opened | 2026-12-05 |
| Status | internal form fixed and its data conventions verified against QM; permanent levels prototyped and scored against QM on 24 small molecules; prototype measurements done (2026-12-05); in molnex: Slater kernels, local frames and the permanent pair energy, ESP and the rank fit, 51 tests; induction and the shell projection not yet |
| Chain | `general-ff` (charter step 2, first interaction) |
| Source | operator ruling 2026-12-05: "the internal form must be exportable as point-charge electrostatics, multipoles, polarizable and so on; the user chooses the complexity"; design delegated to the agent the same day |
| Owner of the code | **molnex** (operator ruling 2026-12-05: "build it in molnex first, do not go into molpy; molpy only provides I/O"): kernels, energies, projections under `molpot`; molpy: engine files only |
| Training | none in part A |

## Goal

One internal electrostatic description per system, rich enough that every simpler one is a
projection of it. The user names a level; the export is that level's force field plus a residual
report saying what the level lost. Nothing is retrained per level.

## The internal form (fixed 2026-12-05)

The internal charge form is **the MBIS density model itself**, which is what the data identify
directly (THEMol, arXiv:2605.14973: MBIS partition of the PBE0/def2-TZVPD density, DZVP on
iodine). Per atom, with μ and Θ held in a local frame built from the covalent neighbours:

| Part | Parameters | THEMol MBIS column | Convention (verified below) |
|---|---|---|---|
| nucleus | Z, a point charge | `number` | — |
| valence shells | per shell: population N_k, inverse width 1/σ_k; density N_k / (8π σ_k³) · exp(−r/σ_k), negative charge | `mbis_shells`: `population`, `inverse_width` (Å⁻¹) | Σ_k N_k = Z − q, exact in the data |
| net charge | q = Z − Σ_k N_k (derived, not independent) | `atomic_charge` (e) | — |
| dipole | μ (3) | `dipole_*` (e·Å) | physical μ = **−** stored (the stored one is the electron density's moment) |
| quadrupole | Θ (5), Buckingham traceless, V = Θ_ab R_a R_b / R⁵ | `quadrupole_**` (e·Å²) | physical Θ = **−** stored |
| polarizability | α, isotropic | `atomic_volume` (Å³) × free-atom α / free-atom volume | scaling rule from the literature; not verified here |
| Thole width | a | — | one constant until data identify more |

So the form has three electrostatic ingredients beyond a point charge: the **smeared** charge
(penetration at contact), the **anisotropy** (μ, Θ), and the **response** (α). Not in the form:
anisotropic polarizability, charge flux.

**Conventions, verified against QM** (PBE0/def2-TZVPD recomputed with PySCF 2.15.1 on small
records; scripts `qm_esp.py`, `qm_quadrupole.py` in the step-2 prototype directory). The paper
and the dataset card state units only.

- Dipole: Σ q x − Σ μ_stored equals the QM molecular dipole to 1e-4 e·Å on 4 of 4 molecules;
  with the other sign it is off by up to 0.3 e·Å.
- Quadrupole: the traceless QM molecular second moment minus the charge and dipole
  contributions equals f · Σ S_stored with f = −0.6666 ± 0.001 on 5 of 5 molecules, i.e.
  S_stored = −(3/2)(M − tr M / 3): Buckingham's quadrupole, of the electron density.
- What each ingredient is worth against the **QM** ESP, RMS in kcal/(mol·e), range over 4
  molecules:

  | Description | at 1.0 vdW | at 1.4 vdW | at 2.0 vdW |
  |---|---|---|---|
  | QM ESP itself | 13.8 – 27.7 | 7.0 – 17.7 | 3.8 – 10.6 |
  | point q | 8.7 – 12.4 | 2.3 – 5.1 | 0.9 – 2.4 |
  | point q + μ | 8.4 – 11.4 | 1.3 – 2.3 | 0.27 – 0.70 |
  | point q + μ + Θ | 8.1 – 10.4 | 1.06 – 1.57 | 0.18 – 0.33 |
  | shells + μ + Θ (the internal form) | 2.0 – 3.8 | 0.71 – 1.22 | 0.18 – 0.33 |

  Dipoles matter at every distance; the smeared shells matter at contact (a factor 3 at the
  vdW surface); the quadrupole is the smallest of the three. Four molecules, one geometry each.

Literature still to fix before code (spec-first): local-frame conventions (AMOEBA; Ren & Ponder
2003), Thole damping (Thole 1981; van Duijnen & Swart 1998), volume-scaled polarizabilities
(Tkatchenko & Scheffler 2009), MBIS (Verstraelen et al. 2016), restrained ESP charge fitting
(Bayly et al. 1993), pre-polarized charges (Cerutti et al. 2013).

## Levels

Two independent choices, not one ladder:

| | no polarization | induced dipoles (Thole) |
|---|---|---|
| **charges** | `charges` — every Class-I engine | `charges+pol` — molpy's existing `polarization thole`, LAMMPS `pair amoeba` |
| **charges + dipoles** | `dipoles` | `dipoles+pol` |
| **charges + dipoles + quadrupoles** | `multipoles` | `multipoles+pol` = the internal form (AMOEBA-like) |

A user picks a cell. `multipoles+pol` is the identity. Every other cell is a projection:

- **Lowering the permanent rank** (down a column). Not truncation: dropping μ and Θ changes the
  field outside the molecule. The lower-rank moments are **refitted to the electrostatic
  potential of the full permanent multipoles** on shells around the molecule, with the total
  charge fixed, topologically equivalent atoms tied (`atoms.equi_index`), and a declared
  restraint. Linear least squares; the residual is the ESP error on held-back shells and the
  error of the molecular dipole and quadrupole.
- **Removing polarization** (right to left). A fixed-charge field cannot respond. Two declared
  options, the user's choice, both reported: `gas` (drop α: correct for an isolated molecule,
  under-polarized in a liquid) and `prepolarized` (add half of the dipole the internal form
  induces in a declared reference environment, the IPolQ rule; the environment is a parameter,
  not a default hidden in code).
- The two commute only approximately; the order is fixed (polarization first, then rank) and
  stated in the report.

## In molnex so far (2026-12-05)

| Module | What | Tests |
|---|---|---|
| `molpot/potentials/elec/slater.py` | `slater_potential(r, k)` → V, V′, V″ of a unit shell; `slater_overlap(r, a, b)` → Coulomb energy of two unit shells (equal-exponent form within 1e-3 relative) | 18, against numerical quadrature of the densities |
| `molpot/potentials/elec/local_frame.py` | `LocalFrames(first, second)`; `LocalFrames.from_bonds(numbers, bond_index, pos)`; `forward(pos)`, `to_lab`, `to_local` | 8: orthonormal, round trip, rigid rotation, turned group, linear group, linear molecule refused |

| `molpot/potentials/elec/slater_multipole.py` | `SlaterMultipole(cutoff=, special=, coulomb=)`, a `PairPotential`: permanent energy of nuclei + shells + point μ + point Θ; parameters at the call (`core`, `shell_population (N, S)`, `shell_inverse_width (N, S)`, `dipole`, `quadrupole`, laboratory frame) | 9: closed form against one atom's energy in the other's potential (autograd gradient and Hessian) at 1.6 / 3.0 / 6.5 Å to 1e-10, far-field point limit, exchange symmetry, rigid-motion invariance, special weights and cutoff, forces sum to zero |

On real data: the 480 prototype dimer geometries (`check_torch.py`) — `SlaterMultipole` differs
from the numerically integrated energy by 0.016 / 0.032 / 0.090 kcal/mol (mean, contact 1.5 /
1.2 / 1.0), half of the quadrature's own two-way asymmetry at every separation, i.e. inside the
quadrature's error. The closed form is the accurate one; the prototype table above stands.

`SlaterMultipole` traces as one graph with 0 breaks (slow-tier test) and prices an imaged pair
at its image (`pairs.pair_diff` / `pairs.shifts`, as `PairPotential.geometry` does).

| Module | What | Tests |
|---|---|---|
| `SlaterMultipole.potential_at(points, pos, **params)` | ESP of one molecule's internal form at probe points (no cutoff) | 1: equals the pair energy of a unit probe charge |
| `molpot/potentials/elec/esp_fit.py` | `VdwShells(scales, points=80).points(pos, radii)`; `PointMultipoleFit(points, pos, classes, coulomb=, dipoles=)` with `.fit(target, charge=, dipole=, restraint=)` and `.potential(charge, dipole)` — class-tied, total charge held, harmonic restraint λ in Å⁻² | 9: charges recovered, charges+dipoles reproduce their potential, ties and total charge hold on an unreachable target, strong restraint → class means, restraint monotone |

On real data (`check_fit.py`, the 24 small MBIS molecules): the charge shifts of all four fits
(q / q+μ, λ = 0 / 1e-3) equal the prototype's to 6e-9 e. Residual against the internal form at
1.6 vdW, kcal/(mol·e): MBIS charges kept 2.07; q refit 1.06 (λ=0) / 1.31 (λ=1e-3); q+μ refit
0.25 / 0.33. The residual report is the caller's one line: `fit.potential(...) − target`.

The level export so far is therefore: `potential_at` → `PointMultipoleFit.fit` →
(`LocalFrames.to_local` for fitted dipoles) → molpy I/O. Composition stays in the caller.

Not yet: the induction potential in these
units (the existing `molpot.potentials.Polarization` is in eV and takes its field from point
charges only); the polarization switch (`gas` / `prepolarized`); shells → short-range pair term; engine export.

## Primitives (planned in molpy before the ruling above; now molnex's, names to be re-decided there)

| Operation | Returns |
|---|---|
| `ff.fit_multipoles(frame, rank)` — permanent moments of rank 0 / 1 / 2 fitted to the field's own higher-rank ESP | `(ff, residual)` |
| `ff.fold_polarization(frame, rule)` — `gas` or `prepolarized(environment)` | `(ff, residual)` |
| engine files — `molpy.io`; a level an engine cannot hold is refused by name | files |

New in molrs first: an `atoms`-column convention for local-frame μ and Θ with a frame-definition
style; a permanent-multipole kernel (energy, forces including the torques carried to the frame
atoms); the ESP evaluator the fit needs. `polarization thole` exists and is extended from
"on charges" to "on the permanent multipoles of the declared rank".

## Part A — projection with reference values as the source (no training, no GPU)

Same logic as step 1: prove the projections before any network predicts the internal form. The
source is the MBIS value itself.

1. Prototype in Python outside the repo (as step 1 did), on a development sample of the MBIS
   shard: local frames, ESP of the full multipoles, the rank fit, α from volumes.
2. Measure, per level, against the internal form: ESP RMSE on shells at 1.4–2.0 vdW radii;
   molecular dipole and quadrupole error; dimer electrostatic and induction energy with the
   step-1 dimer protocol (geometries from seeded rigid placement).
3. Move the operations into molrs with unit tests; reproduce the prototype's table.
4. Pre-registered held-out panel (a different slice of the shard) before the levels' numbers are
   quoted anywhere.

Acceptance of part A:

1. `multipoles+pol` → `multipoles+pol` is the identity; rotating or re-conforming a molecule
   leaves local-frame moments unchanged and rotates lab-frame ones.
2. Each lower level's residual report reproduces independently computed ESP and moment errors.
3. `charges` fitted here reproduce the internal form's ESP better than the MBIS monopoles alone
   (the charter's claim; if not, the claim is withdrawn and said so).
4. `charges` and `charges+pol` decks run in LAMMPS and agree with molpy's energy and forces at
   the export-parity tolerance. `dipoles*` / `multipoles*` parity needs an engine with the
   AMOEBA package and full multipole input; if none is available it stays open, named.
5. The panel table is produced under the pre-registration.

## Prototype evidence: lowering the permanent rank (2026-12-05)

64 molecules spread over MBIS shard 0, one geometry each, conventions as fixed above. Reference:
the ESP of the point q + μ + Θ (shells not yet included in this fit). Fitted on shells at 1.4 and
1.8 Bondi radii, scored on 1.6 and 2.0. RMS error in kcal/(mol·e), mean / median over molecules;
the reference ESP has RMS 17.5. Script `esp.py`, rows `esp-64.json`.

| Permanent description | ESP error against the reference |
|---|---|
| MBIS charges as they are | 1.42 / 1.37 |
| MBIS charges + MBIS dipoles | 0.90 / 0.92 |
| charges refitted, equivalent atoms tied | 0.68 / 0.69 |
| charges refitted, free | 0.55 / 0.53 |
| charges + dipoles refitted | 0.04 / 0.03 |

- Refitting charges to the multipole ESP halves the error of using the MBIS monopoles
  (acceptance 3, development sample).
- Refitted charges + dipoles reproduce the multipole ESP to 0.2 % of its size beyond 1.4 radii;
  the quadrupole level adds little there once the lower ranks are refitted.
- The unrestrained fit moves charges by 0.17 e RMS, 0.49 e at most: the known instability on
  buried atoms. The fit needs its declared restraint before these charges are used, and the
  restraint will give back part of the gain.
- Not yet measured: the shells' contribution in the fit, contact distances, polarization.

## Prototype evidence: every permanent level against QM (2026-12-05)

24 smallest neutral records of a 1500-record sweep of shard 0 (10–16 atoms, elements up to Cl),
PBE0/def2-TZVPD recomputed. Lower levels are refitted to the **internal form's** ESP on shells at
1.4 and 1.8 Bondi radii (equivalent atoms tied; ridge weight λ toward the MBIS values) and
scored against **QM**. RMS error, kcal/(mol·e), mean over molecules. Script `levels_qm.py`,
rows `levels-qm-24.json`.

| Description | 1.0 vdW | 1.2 vdW | 1.6 vdW | 2.0 vdW | charge shift (e, RMS) |
|---|---|---|---|---|---|
| QM ESP itself | 21.1 | 15.5 | 10.0 | 7.0 | |
| **internal form** (shells + μ + Θ) | 2.69 | 1.40 | 0.50 | 0.22 | |
| point q + μ + Θ, MBIS | 8.90 | 2.91 | 0.56 | 0.22 | |
| point q + μ, MBIS | 9.62 | 3.81 | 1.33 | 0.71 | |
| point q + μ, refitted, λ = 0 | 8.31 | 2.70 | 0.55 | 0.25 | 0.25 |
| point q + μ, refitted, λ = 1e-3 | 8.58 | 2.88 | 0.64 | 0.29 | 0.02 |
| point q, MBIS | 9.87 | 4.73 | 2.15 | 1.34 | |
| point q, refitted, λ = 0 | 9.23 | 3.72 | 1.24 | 0.63 | 0.18 |
| point q, refitted, λ = 1e-3 | 9.15 | 3.93 | 1.43 | 0.75 | 0.05 |
| point q, refitted, λ = 1e-2 | 9.44 | 4.22 | 1.63 | 0.89 | 0.02 |
| point q fitted to QM directly (ceiling of the level) | 8.85 | 3.58 | 1.21 | 0.63 | 0.17 |

- **The projection loses nothing a point-charge model could have kept**: charges projected from
  the internal form reach the ceiling of charges fitted on QM itself (1.24 vs 1.21, 0.63 vs
  0.63). The internal form is a sufficient source for the `charges` level.
- Against QM, projected charges cut the MBIS monopoles' error by 42 % unrestrained and by 33 %
  with a restraint that keeps the charges within 0.05 e of MBIS (λ = 1e-3). λ = 1e-3 is the
  working default until the dimer and condensed-phase checks say otherwise.
- `dipoles` (q + μ refitted) equals the full point multipoles beyond 1.4 radii (0.55 vs 0.56).
- At contact every point description is 3–4 times worse than the internal form; only the
  smeared shells repair that. A level without them needs its short-range pair term to absorb the
  penetration energy — the same kind of coupling step 1 found between 1-4 scales and torsions.
- Limits: small molecules only (10–16 atoms), one geometry each, elements H B C N O F Si S Cl.

## Prototype evidence: local frames across a conformational change (2026-12-05)

6 small records with a rotatable heavy-atom bond; one side turned rigidly by 60°, 120°, 180°
(not relaxed), QM recomputed at each geometry. The moments are the original geometry's, carried
in each atom's local frame (z to the first neighbour, x from the second; neighbours ordered by
atomic number then index; a one-neighbour atom borrows its neighbour's next neighbour). RMS ESP
error against QM, kcal/(mol·e), mean over molecules. Script `frames.py`, rows `frames-8.json`.

| Description | original, 1.4 / 2.0 vdW | turned 60° | turned 120° | turned 180° |
|---|---|---|---|---|
| point q | 3.46 / 1.58 | 3.81 / 1.76 | 3.65 / 1.71 | 3.50 / 1.64 |
| internal form, local frame | 0.86 / 0.22 | 1.63 / 0.69 | 1.62 / 0.74 | 1.37 / 0.63 |
| internal form, moments left in the lab frame | 0.86 / 0.22 | 3.06 / 1.39 | 4.49 / 2.12 | 4.81 / 2.28 |

- The local frame is necessary: moments left in the lab frame are worse than bare charges after
  a 120° turn.
- It is not sufficient: carried to another conformer the internal form's error grows two- to
  threefold (0.22 → 0.63–0.74 at 2.0 radii), still less than half of the charges' error. This is
  the conformational dependence of the moments, which one geometry per molecule cannot
  identify — the limit stated below, now with a size. Polarization would recover part of it
  (the turned group's field induces the change); that is the next thing to measure.
- Six molecules; rigid, unrelaxed turns exaggerate the change.

## Prototype evidence: polarizability from MBIS volumes (2026-12-05)

Same 24 small records; QM static polarizability by finite field (±0.002 a.u., PBE0/def2-TZVPD).
α_A = α_free · V_A / V_free with V_free the free atom's ⟨r³⟩ computed at the same level
(H 7.82, B 47.1, C 34.6, N 26.0, O 22.5, F 18.6, Si 99.5, S 75.4, Cl 65.3 bohr³) and α_free the
Schwerdtfeger–Nagle 2018 values **typed from memory; the table could not be fetched and must be
checked before these numbers are used**. Script `polar.py`, rows `polar-24.json`.

| Model | isotropic α vs QM: mean, RMS, max | anisotropy |
|---|---|---|
| additive Σ α_A (molpy's `polarization thole`, molecule as one group) | +6.6 %, 10.1 %, 20 % | none by construction (QM mean 46 bohr³) |
| all intramolecular pairs Thole-coupled, a = 0.39, same α_A | −13.7 %, 14.8 %, 22 % | 71 % of QM's, correlation 0.96 |
| additive with one α/V ratio per element fitted to these 24 | 4.7 % RMS | — |

- The additive rule is right to 10 % with no fitted parameter. That is the working α.
- The coupled model has the right anisotropy pattern and the wrong size with these α: coupling
  needs its own, larger atomic α (as AMOEBA's are). Not adopted now.
- The fitted per-element ratios are not adopted: 24 molecules do not identify them (hydrogen's
  comes out at a ninth of the scaling rule's).

## Prototype evidence: what each ingredient is worth in a dimer (2026-12-05)

12 heterodimers of the small records, 8 seeded orientations × 5 separations (smallest
r / (R_i + R_j), Bondi radii), 480 geometries. No QM: every level against the internal form,
whose shells are integrated numerically (quadrature noise 0.16 kcal/mol at contact 1.0, 0.06 at
1.2, 0.03 at 1.5; 1.1 at 0.8, where the numbers are indicative only). kcal/mol.
Script `dimers.py`, rows `dimers-12.json`.

| Contact r / (R_i + R_j) | 0.8 | 0.9 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|
| electrostatic energy of the internal form, mean magnitude | 6.3 | 2.4 | 1.12 | 0.50 | 0.27 |
| penetration: internal − point multipoles, mean | −6.1 | −2.2 | −0.81 | −0.11 | −0.005 |
| induction (additive α, mutual between the molecules), mean | −0.65 | −0.37 | −0.23 | −0.10 | −0.04 |
| `MBIS q` vs point multipoles, RMSE | 0.63 | 0.44 | 0.32 | 0.19 | 0.10 |
| `charges` (refitted) vs point multipoles, RMSE | 0.49 | 0.33 | 0.23 | 0.12 | 0.05 |
| `dipoles` (refitted) vs point multipoles, RMSE | 0.13 | 0.08 | 0.06 | 0.03 | 0.01 |

Order of importance between molecules at contact: **penetration ≫ induction ≈ anisotropy lost
by charges ≫ quadrupole**. Consequences for the design:

- The smeared shells are the largest single ingredient at and inside van der Waals contact
  (hydrogen-bond distances are near 0.8). A level without them does not lose that energy — its
  short-range pair term is fitted with it folded in; so removing the shells is a projection
  **into the pair term**, not into the charges. This couples step 2's electrostatics to the
  short-range form, and it is why the charter lists them together.
- Refitting charges recovers a quarter to a half of what monopoles lose; adding refitted dipoles
  recovers nearly all of the rest.
- Induction is as large as the anisotropy the charges lose. A fixed-charge level therefore needs
  the pre-polarization rule to be worth more than the dipoles are.

## Part B — the model predicts the internal form (later, own spec)

Heads for q, local-frame μ and Θ, α on `Rondo(general_ff)`, supervised by MBIS per atom. Opens
only after part A, and no training starts before the production checklist.

## Known limits, stated now

- MBIS moments are one partition of one gas-phase density per molecule, one geometry each. The
  conformational dependence of the moments is not in the data; the local frame carries all of it.
- There is no QM ESP and no QM dimer data on this machine. Part A measures how much each level
  loses **relative to the internal form**, not how close the internal form is to QM. That second
  claim needs data this machine does not have and is not made.
- Intramolecular electrostatics (1-4 and beyond) change with the level; the coupling to torsions
  found in step 1 applies again and is handled by the same `absorb_one_four` idea, extended —
  scoped when part A reaches it.

## Out of scope

Bonded cross terms and the short-range pair form (later interactions of step 2); training;
condensed-phase validation.
