# general-ff-01: projecting a Class-I field onto a target profile

| Field | Value |
|---|---|
| Opened | 2026-12-04 |
| Status | operations 2 and 3 implemented in **molnex** (`molpot/classical/convention.py`, ported 2026-12-05 after the operator's ruling that all of this chain's code is molnex's; the molpy branch `feat/profile-projection` holds the first, uncommitted implementation, now superseded); acceptance 1, 2, 3, 4, 6 met on the 64-scan sample (4 up to LAMMPS' own near-planar clamp); 5 scored on the pre-registered panel: lines 1 and 2 pass, line 3 fails on RMSD — traced to minimum switching, refinement not opened; dimers against the source field make the σ refit the default. Step 1 is complete on single points, relaxed minima, LAMMPS export and dimers; not tested in MD |
| Chain | `general-ff` (charter `general-ff-00-charter.md`, step 1) |
| Owner of the code | molpy / molrs (`crates/molrs/src/ff/form_conversion/`), bound in `molpy`; molnex composes and validates |
| Training | none |

## Goal

Given one system — a typed `Frame` and its `ForceField`, per-instance parameters as
`Rondo.parameterize` / `ByteFF` write them — produce the same system in a **target profile's
functional form**, with a residual report. First source: the ByteFF-26 form (official weights).
First targets: `gaff2`, `opls-aa`. Projection is onto the form; nothing is merged onto published
atom types (operator ruling 2026-12-04).

## Profiles

| | source (ByteFF-26) | `gaff2` | `opls-aa` |
|---|---|---|---|
| bond / angle | harmonic | harmonic | harmonic |
| proper | periodic, n = 1..4, phases 0° / 180° | periodic | `opls` (K1..K4) |
| improper | cvff | cvff | cvff |
| LJ mixing | arithmetic | arithmetic | **geometric** |
| 1-4 LJ / Coulomb | 0.5 / 0.8333 | 0.5 / 0.8333 | 0.5 / **0.5** |

`gaff2` is the source's own form: its projection must be the identity, which makes it the
round-trip check. `opls-aa` differs in three places; one is exact, two are not.

## Primitives

Composition is the caller's; there is no one-call `project`. A profile is data (styles, mixing,
1-4 scales), and the caller applies three operations in this order.

| # | Operation | Exists | Exact | What it does |
|---|---|---|---|---|
| 1 | `ff.to_form("dihedral", "opls")` | yes | yes | change of basis; refuses a row outside the image |
| 2 | `ff.fit_mixing(rule)` → `(ff, residual)` | branch | no | per-atom σ refitted so that the target rule reproduces the source rule's pair σ over every atom pair of the system; ε is untouched between arithmetic and geometric; `sixthpower` is refused until it has its own fit |
| 3 | `target.absorb_one_four(frame, reference)` → `(ff, residual)` | branch | no | the 1-4 pair energy the target conventions lose (Coulomb scale, and the LJ change left by step 2) is a function of each proper's `φ` at the field's own `r0` / `θ0`; its Fourier coefficients n = 1..4 go into that proper's `k`, its φ-averaged gradient into the `r0` of the three bonds and the `θ0` of the two angles on the path (`Δr0 = −g / 2K`). A 1-4 pair reached by several propers is shared equally; pairs that are also 1-2 / 1-3 are skipped. The curve's own constant is dropped (it moves no force and no relative energy); the row is given the constant `dihedral opls` implies for its cosines, so it stays inside that style's image. In `dihedral periodic` (positive `k`, phase 0° / 180°) that constant is a periodicity-0 term on most folded rows (60 of 82 in the first scan); the `opls` row needs none |

Operation 3 needs the frame (which rows lie on which path) and both fields. It is first order:
it removes the φ-dependent energy and the mean strain, and leaves the φ-dependence of the strain,
which a Class-I form without bond-torsion and angle-torsion cross terms cannot hold.

**Residual report** (returned, never printed or stored by the operation): per operation and per
row — the fitted change, the unrepresented part (pair-σ relative error; RMS of the 1-4 difference
outside the Fourier basis), and the largest parameter shift. The caller decides what is acceptable.

## Prototype evidence (2026-12-04)

Official ByteFF-26 member-01, 64 THEMol torsion scans spread evenly over TorsionScan-42, every QM
frame of each scan; operations 2 and 3 written in Python against molnex's own evaluator. Per-scan
RMSE of the centred relative energy (kcal/mol) and of the force (kcal/(mol·Å)), mean / median
over scans. Scripts and rows: `/mdata/lijichen/molcrafts/corpora/runtime/general-ff-01-prototype/`.

| Target-convention field | vs source field, E | vs source field, F | vs QM, E | vs QM, F |
|---|---|---|---|---|
| source itself | — | — | 1.057 / 0.775 | 5.633 / 4.657 |
| same parameters, OPLS conventions (no projection) | 0.618 / 0.336 | 1.067 / 0.942 | 1.308 / 0.901 | 5.685 / 4.720 |
| + 1-4 into proper `k` only | 0.329 / 0.208 | 1.121 / 0.967 | 1.106 / 0.841 | 5.701 / 4.710 |
| + 1-4 into `k`, `r0`, `θ0` | 0.162 / 0.106 | 0.768 / 0.641 | 1.027 / 0.781 | 5.682 / 4.673 |
| + σ refit (operations 2 + 3) | 0.146 / 0.094 | 0.749 / 0.581 | 1.084 / 0.823 | 5.710 / 4.701 |

Read:

- Reading a ByteFF parameter set under OPLS conventions without projecting costs 0.62 kcal/mol
  against the field itself and 24 % of its accuracy against QM. This is the error a user makes
  by copying parameters across forms.
- The projection brings the field back to within 0.15 kcal/mol and 0.75 kcal/(mol·Å) of the
  source, and to the source's accuracy against QM (1.08 vs 1.06; 5.71 vs 5.63).
- Folding the 1-4 difference into the torsions alone repairs the energy and not the force; the
  equilibrium shifts are what move the force.
- The Fourier basis loses almost nothing of the 1-4 curve (unrepresented RMS 0.0005 kcal/mol).
  What remains — 0.75 kcal/(mol·Å) — is the φ-dependent strain.

Not established by this prototype:

- **Intermolecular effect of the σ refit.** Scans are intramolecular; the refit halves the
  pair-σ RMS error (3.2 % → 1.3 %) but its worst pair got worse in some molecules (up to 91 %,
  from atoms with near-zero ε under a log-σ fit weighted by ε^¼). The library fit must weight by
  pair energy, and the dimer panel decides whether refitting beats keeping σ.
- **Outliers.** Largest shifts in the sample: `Δk` 10.7 kcal/mol, `Δθ0` 16°, `Δr0` 0.06 Å. A
  first-order shift of that size is outside its own validity; the report must flag such rows.
- **Relaxed geometries and MD.** Every number is a single point at QM geometries.
- One member, one shard, 64 scans.

## Library evidence (2026-12-04)

molpy `feat/profile-projection` on `077d08d1`, Rust 1.100.1; 19 `ff::form_conversion` unit tests
pass (7 new), clippy and rustfmt clean. Same 64 scans, source field and evaluator as the prototype;
script `library.py`, rows `rows-64-library.json`, log `library64.log` in the prototype directory.

| Target-convention field | vs source E | vs source F | vs QM E | vs QM F |
|---|---|---|---|---|
| operation 3, σ kept — library | 0.1617 / 0.1063 | 0.7670 / 0.6406 | 1.0265 / 0.7811 | 5.6806 / 4.6733 |
| operation 3, σ kept — prototype | 0.1619 / 0.1063 | 0.7681 / 0.6406 | 1.0266 / 0.7811 | 5.6820 / 4.6733 |
| operations 2 + 3 — library | 0.1266 / 0.0902 | 0.7104 / 0.5693 | 1.0823 / 0.8245 | 5.7123 / 4.7021 |
| operations 2 + 3 — prototype | 0.1456 / 0.0938 | 0.7487 / 0.5813 | 1.0840 / 0.8230 | 5.7101 / 4.7012 |

- Operation 3 agrees with the prototype to rounding (1e-13) on 62 of 64 scans. The other two are
  nitriles: the prototype skipped linear propers, the library folds the pair's energy into the
  bonds and angles of a linear path too, and is closer to the source on both (scan 11700: E 0.012
  vs 0.027, F 0.43 vs 0.50). The library behaviour stands.
- Operation 2 is a different fit by decision (weights `count · εi εj`, not `ε^¼`), so it is not
  expected to match: pair-σ RMS error 1.38 % → 0.36 % (mean over scans), and the combined
  projection is closer to the source than the prototype's (max E gap 0.60 vs 1.01). The worst
  single pair is not repaired: mean of the per-molecule maximum 11.9 % → 12.3 %, largest 102 %,
  on pairs whose ε product is near zero. Whether that matters is the dimer panel's question.
- Residual strain the first-order shift cannot hold: bond 0.16, angle 0.39 kcal/mol (RMS, σ kept).
- Base: molpy local `dev` `077d08d1` = `Roy-Kid/molpy` `dev` (`f38ca6e3`) + the local LAMMPS-deck
  commit, their `engine/lammps.py` conflict resolved 2026-12-04; unpushed. molnex imports
  `molpy.protocols` from that commit.

## Acceptance evidence (2026-12-05)

molpy `feat/profile-projection` on `eebbc4bd` (Rust 1.100.1). Priced by molpy's own evaluator
(`PotentialCompiler(ff).compile(frame).evaluate`), which agrees with molnex's on the source field
to 4e-12 kcal/mol and 1e-11 kcal/(mol·Å). 64 scans, 1368 QM frames. Scripts `accept12.py`,
`shifts.py`; rows `rows-64-accept12.json`, `shifts-64.json` in the prototype directory.

- **Acceptance 1.** `reference.fit_mixing("arithmetic")` then `absorb_one_four(frame, reference)`
  under the source's own conventions: every shift 0, pair-σ error 0, energy and force differences
  exactly 0.0 on all frames.
- **Acceptance 2.** `to_form("dihedral", "opls")` on the projected field, σ kept and σ refitted:
  64 / 64 converted, 0 refused; largest difference from the periodic field 6e-14 kcal/mol
  (absolute, not centred) and 3e-14 kcal/(mol·Å).
- **Acceptance 6.** 10 019 shifts (σ kept). Absolute size, median / p90 / p99 / max:

  | Parameter | rows | median | p90 | p99 | max | bound | rows past it |
  |---|---|---|---|---|---|---|---|
  | bond `r0` (Å) | 2054 | 0.0007 | 0.0048 | 0.017 | 0.059 | 0.02 | 15 |
  | angle `θ0` (°) | 3127 | 0.24 | 1.05 | 3.5 | 16.3 | 5 | 11 |
  | proper series (kcal/mol) | 4838 | 0.093 | 0.48 | 1.6 | 10.8 | 2 | 29 |

  The bounds sit near the sample's p99. 55 rows in 21 of 64 scans pass one. Those scans are
  where the projection is worst: 0.262 kcal/mol and 1.18 kcal/(mol·Å) from the source, against
  0.113 and 0.57 for the other 43, and the four worst scans by energy are all among them. They
  are also where projecting matters most — unprojected they are off by 1.29 kcal/mol against
  0.29. The largest shifts are on sulfonyl, ammonium and fused-ring centres (scan 59800: two
  angles moved 16°).

## Held-out panel — pre-registration (2026-12-05, written before any number from it exists)

**Panel.** THEMol TorsionScan-46 (`census/TorsionScan-46/torsion_46.h5`), 128 scans at indices
`k · (len // 128)`, a scan the loader refuses is skipped. Every QM frame of each scan. Official
ByteFF-26 member-01. Nothing in this spec was developed on shard 46; "held out" means held out
from the development of the projection, not from ByteFF's training.

**Arms.** (a) same parameters read under OPLS conventions; (b) operation 3, σ kept;
(c) operations 2 + 3. All priced by molpy's evaluator.

**Scores**, per scan, reported as mean / median over scans:

- *S1, single point at QM geometries.* RMSE of the centred relative energy and of the force,
  against the source field and against QM.
- *S2, relaxed geometries.* Every QM frame is relaxed twice from the same start, under the source
  field and under the arm (`Lbfgs`, `fmax = 0.01` kcal/(mol·Å), at most 2000 steps, no
  constraint). RMSE over frames of the centred difference of the two minimum energies; mean
  Kabsch RMSD between the two minima, all atoms. A frame where either run does not converge is
  dropped from both and counted.
- *S3.* S1 and S2 for arm (b), split by whether the scan has a row past the bounds declared under
  acceptance 6 (0.02 Å, 5°, 2 kcal/mol).

**Lines**, for arm (b):

1. S1 against the source: mean energy ≤ 0.20 kcal/mol, mean force ≤ 0.90 kcal/(mol·Å) (the
   development sample gave 0.162 and 0.767).
2. S1 against QM: mean energy within 5 % of the source field's own.
3. S2: mean energy ≤ 0.25 kcal/mol and mean RMSD ≤ 0.05 Å, and better than arm (a) on both.

**Decision.** The least-squares refinement of the next section is opened if line 3 fails, or if
in S3 the flagged scans' S2 energy is more than twice the clean scans'. Arm (c) is reported with
no line: whether refitting σ is worth it is decided on dimers, and there is no dimer data here.

## LAMMPS parity (2026-12-05)

LAMMPS 22 Jul 2025 Update 4 (`atomiverse-peo-cpu/build/lammps-peo-hybrid/lmp`, packages KSPACE
MOLECULE OPENMP RIGID). 64 scans × 3 conformers × {σ kept, σ refitted}, each at the QM geometry
and displaced by a seeded 0.01 Å Gaussian: 768 single points of the projected field in
`dihedral opls`, deck written by `molpy.io.write_lammps_inputs`, against molpy's evaluator.
Tolerance 1e-6 kJ/mol and 1e-5 kJ/(mol·nm) (`interface/tests/native_forcefield_md.py`). Script
`parity.py`, rows `rows-64-parity.json`.

- Energy: 768 / 768 inside tolerance, largest difference 7e-13 kcal/mol.
- Force: 716 / 768 inside. Every one of the 52 outside has a proper with `|sin φ| < 1e-5`
  (50 at QM geometries, 2 displaced), and every single point without one agrees to 6e-13
  kcal/(mol·Å). The largest difference is 6.6e-4 kcal/(mol·Å).
- Cause: LAMMPS' `dihedral_style opls` replaces `sin φ` by 1e-5 when it is smaller, so its force
  on such a dihedral is not the derivative of its own energy. Split by term on one case, bonds,
  angles and impropers agree to 2e-13 and the whole difference is the dihedral term. QM-optimised
  planar rings sit exactly there: 172 of the 384 QM-geometry single points have such a dihedral.
  It is a property of the engine, not of the projection or of the deck; a trajectory leaves the
  set at once.

## Held-out panel — result (2026-12-05)

128 scans of TorsionScan-46, 2945 QM frames, no scan refused, no relaxation unconverged. Script
`panel.py`, rows `rows-panel-46.json`. Mean / median over scans.

| | S1 vs source, E | S1 vs source, F | S1 vs QM, E | S1 vs QM, F | S2 energy | S2 RMSD (Å) |
|---|---|---|---|---|---|---|
| source | — | — | 0.962 / 0.728 | 6.018 / 4.629 | — | — |
| (a) unprojected | 0.463 / 0.339 | 1.161 / 1.123 | 1.063 / 0.852 | 6.149 / 4.812 | 0.571 / 0.289 | 0.182 / 0.087 |
| (b) operation 3 | 0.159 / 0.111 | 0.776 / 0.671 | 0.954 / 0.707 | 6.061 / 4.757 | 0.241 / 0.062 | 0.068 / 0.037 |
| (c) operations 2 + 3 | 0.122 / 0.090 | 0.717 / 0.637 | 0.988 / 0.706 | 6.084 / 4.786 | 0.228 / 0.050 | 0.059 / 0.028 |

- **Line 1 passes**: 0.159 ≤ 0.20 and 0.776 ≤ 0.90; the development sample's 0.162 / 0.767 holds.
- **Line 2 passes**: 0.954 against the source's 0.962.
- **Line 3 fails**: energy 0.241 ≤ 0.25 and better than (a) on both, but RMSD 0.068 > 0.05.
- S3: 49 scans have a row past a bound. Flagged / clean — S1 energy 0.237 / 0.110, force
  1.07 / 0.59, S2 energy 0.296 / 0.208, RMSD 0.101 / 0.047. The S2 energy ratio is 1.4, under
  the factor of two.
- **Decision**: line 3 fails, so the least-squares refinement is opened.
- Not explained: the S2 means are carried by a few scans (largest 2.69 kcal/mol; medians 0.062
  and 0.037 Å). The three worst are unflagged and as bad unprojected (2.69 vs 2.63, 2.59 vs
  2.52, 1.96 vs 1.96), which a projection error would not produce; an unconstrained relaxation
  reaching a different minimum under the two fields would. Not checked. (b) beats (a) on S2
  energy in 102 of 128 scans.

## Panel follow-up — minimum switching (2026-12-05, exploratory, after the result)

Not pre-registered; it does not change the verdict above, it decides what the verdict means.
Same 128 scans, script `panel_basin.py`, rows `rows-panel-46-basin.json`. A frame "switched" when
the two minima of the registered S2 differ by more than 30° in the scanned dihedral or 0.3 Å RMSD.

| Arm | frames switched | same-basin frames: energy, RMSD | arm relaxed from the source's minimum: energy, RMSD |
|---|---|---|---|
| (a) unprojected | 471 of 2945 (67 scans) | 0.298, 0.068 | 0.411, 0.139 |
| (b) operation 3 | 140 of 2945 (49 scans) | 0.075, 0.030 | 0.115, 0.042 |

Line 3 failed because 4.8 % of the frames relax into another minimum under the projected field,
not because the minima move: inside a basin the projected minimum sits 0.03–0.04 Å and
0.08–0.12 kcal/mol from the source's, under both numbers of line 3. Unprojected, 16 % switch.

**Design decision (operator delegated, 2026-12-05).** The least-squares refinement is not opened
on this evidence. What the first-order projection leaves is a changed basin for one frame in
twenty; a refinement of `r0` / `θ0` / `k` to the same Class-I form does not obviously address
that, and it costs sampling per molecule. It is reopened if an MD-level comparison (conformer
populations) shows the switched basins matter.

## Dimers against the source field — pre-registration (2026-12-05, before any number)

There is no QM dimer data here, and none is needed for the projection's own question: does the
projected field reproduce the **source field's** intermolecular energy. Only the LJ mixing
differs between molecules (charges are untouched, 1-4 terms are intramolecular).

- Molecules: the first conformer of the first 32 panel scans (shard 46). 32 homodimers (i, i)
  and 32 heterodimers (i, i+1 cyclic).
- Geometries per dimer: 16 seeded random relative orientations × 6 separations, the second
  molecule moved along the centroid axis until the smallest `r / σ_arithmetic` over atom pairs
  is 0.9, 1.0, 1.1, 1.2, 1.4, 1.7.
- Arms: geometric mixing with the source's σ (kept); geometric mixing with each molecule's own
  `fit_mixing("geometric")` σ (refit, fitted per molecule — a heterodimer's cross pairs were in
  neither fit).
- Score: over geometries where the source interaction energy is ≤ 0, RMSE of the arm's
  interaction energy against the source's, per dimer; mean / median / max over dimers, homo and
  hetero separately. Also the same RMSE as a fraction of the dimer's deepest source energy.
- Rule: the σ refit becomes the default of the `opls-aa` composition if its mean RMSE is lower
  than kept for both homo and hetero dimers and its max is not higher; otherwise σ is kept.

## Dimers against the source field — result (2026-12-05)

Script `dimers.py`, rows `rows-dimers-46.json`. 3072 geometries per kind, 94 % bound; mean
deepest source interaction energy −6.3 kcal/mol. RMSE in kcal/mol, mean / median / max over
dimers.

| | σ kept | σ refitted | refit better |
|---|---|---|---|
| homodimers | 0.030 / 0.029 / 0.047 | 0.013 / 0.013 / 0.021 | 32 of 32 |
| heterodimers | 0.030 / 0.029 / 0.046 | 0.013 / 0.012 / 0.024 | 32 of 32 |

The rule is met: **the σ refit is the default of the `opls-aa` composition.** Kept σ is
systematically too repulsive (bias +0.016, refit +0.003). Fitting per molecule carries over to
cross pairs it never saw. Both errors are small — 0.5 % and 0.2 % of the well depth — so the
mixing rule is the minor part of this projection; the 1-4 scale is the major one. The 100 %
worst-pair σ error reported earlier sits on near-zero-ε pairs and does not show in any dimer.
Limits: gas-phase rigid dimers of drug-like neutral and charged molecules, no condensed phase.

## molnex port (2026-12-05)

Operator ruling: "all the code goes into molnex, it is all experimental." The two inexact
operations now live in `src/molpot/classical/convention.py`, on parameter tensors instead of a
molpy `ForceField`:

| Type | Call |
|---|---|
| `PairConvention(mixing, lj14, coul14)` | `.pair_sigma(σi, σj)`, `.one_four(r, epsilon=, sigma=, charge_product=) → (E, dE/dr)` |
| `MixingFit(source, target)` | `.fit(epsilon, sigma) → sigma`, `.residual(epsilon, sigma, fitted) → MixResidual` |
| `OneFourFold(own, reference, coulomb=)` | `.fold(frame, epsilon=, sigma=, reference_sigma=, charge=, bond_k=, bond_r0=, angle_k=, angle_theta0=, torsion_k=) → (r0, theta0, torsion_k, OneFourResidual)` |

Against the molpy implementation on 16 torsion scans (`check_molnex.py`), both arms (fold only;
σ refit then fold): σ agrees to 1e-14 Å, r0 to 4e-16 Å, θ0 to 2e-13°, torsion k to 6e-14
kcal/mol, every residual number to 3e-14, folded / unfolded counts equal. All evidence above
was produced by the molpy implementation and carries over at that precision.

14 unit tests (`tests/test_molpot/test_classical/test_convention.py`): the σ fit is a stationary
point of the objective written out independently; the fold's series equals the cosine
coefficients of the 1-4 difference built from Cartesian positions; the r0 / θ0 shifts equal
−g/2K with g from autograd; a pair two proper rows end on is shared; equal conventions move
nothing.

Cross (NBFIX) rows — corrected the same day after the operator objected to "refused": molnex's
`LJCut` used to refuse a style with a cross row, which was a gap, not a design. `LJCut` now
prices a pair of such types by its own row (`cross=` pair table from `from_style`, parity with
molpy's kernel to 1e-12), and `MixingFit.fit(..., crossed=)` leaves those pairs out of the fit,
as the molpy implementation did. Not ported: per-type averaging — on tensors every term is its own row. The exact change of basis to
`dihedral opls` and the engine files stay molpy I/O.

## Other conventions — numerical equivalence only (2026-12-05)

Operator ruling: no MD, no real simulation; the test of a projection is numerical equivalence
with the source. `targets.py`, 32 torsion scans, molnex implementation, mean RMSE against the
source field (kcal/mol; kcal/mol/Å):

| Target convention (mixing, LJ 1-4, Coulomb 1-4) | naive E / F | projected E / F | max Δr0 Å | max Δθ0 ° |
|---|---|---|---|---|
| amber / gaff2 (arithmetic, 0.5, 1/1.2) | 0 / 0 | 0 / 0 | 0 | 0 |
| opls-aa (geometric, 0.5, 0.5) | 0.529 / 0.948 | 0.120 / 0.621 | 0.026 | 7.0 |
| charmm-like (arithmetic, 1, 1) | 0.616 / 2.02 | **0.939 / 5.74** | 0.21 | 65 |
| gromos-like (geometric, 1, 1) | 0.609 / 1.96 | **0.961 / 5.81** | 0.21 | 65 |

The first-order fold is valid only for a small 1-4 difference. At weight 1 the missing 1-4
Lennard-Jones repulsion is large, the equilibrium shifts leave the harmonic range and the
projected field is worse than the naive one. The fold must not be used there. Those families
do not need it: CHARMM carries separate 1-4 Lennard-Jones parameters per type and GROMOS an
explicit 1-4 pair table, so the source's 1-4 energy is written into the target exactly — a
1-4 pair-table primitive, not yet in molnex. Until it exists, `OneFourFold` is validated for
opls-aa only.

## Acceptance

1. `gaff2` projection of a ByteFF-form system is the identity: energies and forces to rounding.
   **Met**, see below.
2. Operation 1 is exact on every row or refuses, naming the row. **Met** on this sample: all
   rows converted, none refused; the refusal path is covered by molpy's own unit tests only.
3. Operations 2 and 3 on the 64-scan sample reproduce the prototype's table within 1 %. **Met for
   operation 3** (62 / 64 to rounding, two explained); operation 2 differs by design, see above.
4. Projected `opls-aa` systems written by `molpy.io` run in LAMMPS; LAMMPS and molnex agree on
   energy and forces to the existing export-parity tolerance. **Met up to a LAMMPS limit**, see
   below; `dihedral periodic` with periodicity-0 terms was not exported (this build has no
   EXTRA-MOLECULE).
5. Held-out panel, pre-registered before it is scored: relative energy and force against the
   source field and against QM at QM geometries; relative energy at each field's own relaxed
   geometries; dimer interaction energy with and without the σ refit. **Scored**: lines 1 and 2 pass, line 3 fails
   (minimum switching, see the follow-up); dimers scored against the source field, not QM.
6. Every row whose shift exceeds a declared bound is listed in the report. **Met**: the residual
   lists every shift; the bounds are the caller's, declared below.

## Decision this step owes the next

If acceptance 5 shows the φ-dependent strain matters at relaxed geometries, the refinement is a
least-squares fit of the target's bonded parameters to the source field's energies and forces
over geometries the source field generates itself. That costs sampling per molecule, so it is
added only on evidence.

## Out of scope

Atom-type merging; improper form changes; polarization and multipoles; any general style beyond
Class I; training.
