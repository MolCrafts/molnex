# general-ff: one general force field, projected to each target form

| Field | Value |
|---|---|
| Opened | 2026-12-04 |
| Status | charter, direction approved by the operator 2026-12-04; step 1 (projection, no training) opened as `general-ff-01-profile-projection` |
| Source | operator rulings 2026-12-04: "maintain one general force-field form internally and project it to any force-field form"; "every term, short-range and topological terms included, is in the general form, then projected to OPLS, GAFF and so on" |
| Supersedes | the "beat ByteFF-26 term by term on one fixed form" line: `experiments/fullff` R1–R147 (removed from the tree 2026-12-04) and the A100 submission of R145. The `rondo-enc` chain stays closed as it is. |

> **2026-12-05, operator rulings that override rows below:** all code of this chain lives in molnex (molpy provides I/O only); the internal form is molnex's own design and ByteFF-26 is a baseline and a supplier of test numbers, never the source of a projection; acceptance is numerical equivalence, no MD. The current design is `general-ff-03-internal-form` and `general-ff-04-network`.

## Position

The network does not emit the parameters of one published functional form. It emits the
parameters of **one general form** — a superset in which every interaction is as expressive as
the reference data can identify — and a named target force field (GAFF2, OPLS-AA, …) is a
**projection** of it. Training, the loss and every accuracy claim are stated on the general form.
A projection is a separate, deterministic, reported step; it is never trained through and never
feeds back.

What ByteFF-26 does instead: predict one fixed form (harmonic bond / angle, periodic torsion,
LJ 12-6, bond-charge-correction point charges) directly. `molzoo.byteff.ByteFF` reproduces it and
stays as the external baseline; it is not the product.

## Definitions (2 confirmed by the operator 2026-12-04: projection is onto the functional form)

1. **General form** = one molpy `ForceField` declaring general styles. The force field is the
   Hamiltonian (ruling 2026-10-06), so "general" is a property of the force field handed to the
   model, not a new model class.
2. **Target profile** = functional form + conventions: the styles, the mixing rule, the 1-4
   scales, the improper convention, whether polarization exists. `gaff2` and `opls-aa` are
   profiles. A profile is **not** the published parameter table: the projected field has the
   target's form with per-instance parameters, readable by any engine that reads that form.
   Collapsing instances onto shared atom types is a further, separately reported step.
3. **Projection** = the target-profile field closest to the general field as an energy function:
   minimise the Boltzmann-weighted discrepancy of energies and forces over a declared reference
   ensemble. It returns the field and a residual report. Where a term is separable in one
   coordinate and the target holds it exactly, this reduces to molpy's existing `to_form`
   (exact or refuse); where it is separable and lossy, to `fit_form` (least squares + residual).

## Ownership

| Concern | Owner | State |
|---|---|---|
| General styles: kernels, parameters, units | molrs / molpy style registry | to add (01) |
| Torch energy of each general style | `molpot.potentials`, one class per style | to add (01) |
| Parameter heads for the general styles | `molpot.classical` terms | to add (01) |
| The model | `molzoo.rondo.Rondo(general_ff, *, dtype)` — unchanged contract, one head per style | exists |
| Per-coordinate conversion inside a form family | molpy `ForceField.canonical` / `to_form` / `fit_form` | exists |
| System-level projection onto a profile | molpy (CLAUDE.md: form conversion is the IR owner's; molnex adds no conversion registry) | to add (02); only a proposed `project(...)` in `docs/molpot/user-guide/forcefield-system.md` |
| Engine files | `molpy.io` | exists |
| Datasets | MolHub | THEMol on `origin/dev` |

## The general form (candidate; fixed in 01 from the literature, spec-first)

| Interaction | Candidate general style | Why this and not the Class-I style | Projection to GAFF2 / OPLS-AA |
|---|---|---|---|
| Bond | Morse or quartic | anharmonic stretch | harmonic: exact at second order, residual grows with displacement |
| Angle | quartic, plus bond-bond and bond-angle cross terms | the Hessian fit sits on a floor (0.43 in every Rondo S1 run) that the run log attributes to the 1-3 coupling a Class-I form cannot hold | harmonic; cross terms dropped, stiffness refitted, loss reported |
| Proper | full Fourier series, free phases | phases restricted to 0° / 180° cannot hold an asymmetric profile | GAFF2 periodic and OPLS three-term: exact on their image, fitted otherwise |
| Improper | one out-of-plane form | — | cvff / periodic / harmonic by profile |
| Short range | a pair form with its own steepness, per-pair where data identify it | 12-6 is too steep at contact; per-atom σ/ε under a mixing rule is a restriction, not a law | LJ 12-6 under the profile's mixing rule (Lorentz–Berthelot / geometric), fitted over the thermally accessible range |
| Electrostatics | atomic charge + dipole (+ quadrupole if identified), isotropic polarizability, short-range damping | point charges fitted to atom-wise MBIS monopoles reproduce the electrostatic potential poorly; polarization decides the dimer result | fixed point charges fitted to the general field's electrostatic potential, with a declared pre-polarization rule |
| 1-4 | own scales or explicit 1-4 parameters | — | the profile's scales (0.5/0.8333, 0.5/0.5), compensated in the torsion refit |

Three projections are coupled and cannot be done term by term: 1-4 scale ↔ torsions, mixing
rule ↔ every unlike pair, multipoles + polarization ↔ fixed charges. These are why definition 3
is an energy-function fit over an ensemble.

## Order of work (operator approved 2026-12-04)

Pipeline first, generality second: (1) projection onto `gaff2` / `opls-aa` with the official
ByteFF-26 parameters as the source — no new functional form, no training
(`general-ff-01-profile-projection`); (2) the general form grown one interaction at a time —
electrostatics, then bond-angle cross terms, then the short-range pair form — each admitted only
with a data source that identifies it and a measured gain that survives projection; (3) training,
after the production checklist. The table below is the content of those steps, not their order.

## Phases

| # | Content | Gate |
|---|---|---|
| 01 | Fix the general form: one row per interaction with paper, equation, parameters, bounds; styles in molrs, energies in `molpot.potentials`, heads in `molpot.classical`; `canonical` embeds GAFF2 and OPLS-AA into it exactly | embedding a published GAFF2 and OPLS-AA system reproduces its energy and forces to rounding; symmetry and compile tests |
| 02 | Projection onto `gaff2` and `opls-aa` in molpy, with the residual report | embed → project round trip is the identity; the report states, per term family, how much of the general field each profile loses |
| 03 | Train the general form (existing `JointTrainStep`); every parameter family supervised by the data that identifies it | production-training checklist, on the target accelerator, before any run |
| 04 | Validation: general vs projected vs `ByteFF`, at each field's own minima and in LAMMPS MD | the projected fields are no worse than ByteFF-26 on the pre-registered panel; the general field is better |

01 and 02 need no training and no GPU.

## Open questions for the operator

1. ~~Does the general electrostatic form include polarization?~~ Answered 2026-12-05: yes, and the user chooses the exported complexity (point charges, multipoles, polarizable); see `general-ff-02-electrostatics`.
2. Product identity: `Rondo(general_ff)` as proposed, or a new named network?

## Risks

- **Identifiability.** A richer form has more null directions. Earlier Rondo runs already
  collapsed stiffness when relaxed-frame forces were allowed to train it; each added parameter
  needs a named data source or it is not added.
- **Data on this machine.** Three THEMol shards are present (two torsion-scan, one MBIS); no
  Hessian, relaxation or dimer set through MolHub. Phase 03 cannot be scoped until the data
  location is known.
- **Projection loss may dominate.** If the projected GAFF2 / OPLS-AA field is no better than a
  field trained directly in that form, the general form buys nothing for those targets. Phase 04
  measures exactly this; it is a valid negative outcome.
