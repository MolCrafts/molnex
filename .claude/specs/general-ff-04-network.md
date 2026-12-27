# general-ff-04: the trainable network on the internal form

| Field | Value |
|---|---|
| Opened | 2026-12-05 |
| Status | design, awaiting operator review; depends on `general-ff-03` |
| Source | operator ruling 2026-12-05: "design the specification first, then the trainable network" |
| Training | **not started and not authorised by this spec**: the production-training checklist (`.claude/notes/production-training-checklist.md`) gates any run |

## Shape

One named network in `molzoo/<name>/` (name is the operator's; working name `general`), shaped
like every other molzoo product:

```python
Model(form: Potentials, *, dtype, encoder=None, **settings)   # a molix.autograd.Potential
    .features(frame)            -> EncoderFeatures
    .predict(frame)             -> tables                      # every schema of the form
    .price(frame, tables)       -> (B,)
    .energy(frame)              = price(frame, predict(frame)); writes graphs.energy, atoms.energy, the tables
    .forward                    = Derivative(self.energy, wrt=("atoms.pos",))
```

It is constructed from the **form** (`Potentials` of `general-ff-03` interactions), not from a
molpy `ForceField`. For each interaction it reads `interaction.parameters`, groups the
parameters by row kind, and builds one head per (interaction, row kind) from the schema. There
is no table of styles inside the network: an interaction added to the form gets its heads
without a line changing here.

No training-stage arguments on the constructor (ruling 2026-10-11): which loss trains which
parameters is the training step's.

## Encoder

`EncoderFeatures(atom (N, D), bond (Nb, D))` is the whole interface; the default is the
existing covalent-graph encoder, and any encoder with that contract is injected.

Consequences of a graph-only encoder, stated so that nobody is surprised later:

- parameters do not depend on conformation — the form is a force field, not an ML potential;
- topologically equivalent atoms get equal parameters (required by the local frames);
- a molecule and its mirror image get equal parameters — hence no sine torsion terms and no
  pseudo-scalar multipole components (`general-ff-03`).

## Heads

| Head | Rows | Feature | Output map |
|---|---|---|---|
| `AtomHead` | atoms | `atom[i]` | per `Parameter` bounds |
| `BondHead` | bonds | symmetric in `(i, j)` + `bond` | per bounds; `reversal` respected |
| `AngleHead` | angles | symmetric in the two legs, centre distinct | per bounds |
| `ProperHead` | propers | symmetric under `ijkl → lkji` | per bounds |
| `ImproperHead` | impropers | centre distinct, symmetric in the three legs | per bounds |

All five are the existing `SymmetricHead` machinery with the bound map chosen from the schema
(two-sided → `TanhWindow`, one-sided → `ExpAround` about a per-element or GAFF2 prior,
unbounded → linear). Each is a few hundred parameters wide; sizes are powers of two.

Three constrained heads, each because a constraint is not a bound:

1. **Charge** — atomic charges that sum to the molecule's total charge. Bond-charge increments
   over the covalent graph (`q_i = q_i⁰ + Σ_{j∼i} t_ij`, `t_ij = −t_ji`, `q⁰` the formal
   charge spread over the symmetry class): conservation is exact by construction, no linear
   solve, no host sync. (`BondChargeCorrection` exists; EEM is not used: its solve is the one
   non-local step and buys nothing once shells and multipoles carry the anisotropy.)
2. **Shells** — an MBIS atom has one shell per occupied period. Core shells are per-element
   constants (a trainable `(Z_max, S−1, 2)` table initialised from the MBIS element means);
   the valence shell's width is an `AtomHead` output and its population is
   `Z − Σ core − q_i`, so the shells and the charge can never disagree.
3. **Multipoles** — `μ` (3) and traceless `Θ` (5 independent) in the atom's local frame. The
   frame type (z-then-x, bisector, three-fold, z-only) is chosen from `atoms.equi_index` of the
   neighbours; components the site symmetry forbids are masked to zero, not learned to be
   small. Rotation to the laboratory frame is `LocalFrames.to_lab`, inside `energy`.

Polarizability and C6 are not free outputs: one `AtomHead` scalar, the volume ratio
`V/V_free ∈ (0.3, 1.5)`, gives `α = α_free ratio` and `C6 = C6_free ratio²`. One number, one
label (MBIS `atomic_volume`), two interactions consistent by construction.

## What supervises what

Training is the existing joint multi-source step (`JointTrainStep` + `JointDataModule`): each
source predicts the tables once, each objective prices or compares what it needs.

| Source (MolHub, on this machine) | Objective | Parameters it identifies |
|---|---|---|
| THEMol MBIS (430 906 molecules) | regression of tables to labels: charge, valence width, `μ`, `Θ` (local frame, sign and Buckingham convention of `themol-mbis-conventions`), volume ratio | all of `pair:slater/multipole`, `α`, `C6` |
| THEMol Hessian / HessianRelax | partial Hessian on bonded pairs; geometry at the minimum | `r0`, `θ0`, `k = 2Da²`, `k2`, `k_bb`, `k_ba`, improper `k` |
| THEMol TorsionScan / TorsionScanRelax | relative energies and forces along the scan, non-bonded detached | `a_n`; off-equilibrium frames: Morse `a`, `k3`, `k4` |
| dimer energies | interaction energy | `K`, dispersion damping — **no data: these parameters are not predicted in the first version**; they are per-element constants fitted once the data exist |

Rules carried over from the run log of the closed chains, as constraints on the step and not
as hopes: the non-bonded tables are detached in the bonded objectives (a torsion scan must not
move charges); every parameter family has exactly one objective that owns it; losses are
stated on the internal form only — no projected quantity enters a loss.

## Compile and shape

Every table is `(rows, …)` with the padder's static row counts; dead rows are priced at zero by
the existing masks. The induction solve is the one iterative step: a fixed number of
conjugate-gradient iterations (no data-dependent stopping inside the traced region), its
convergence checked in a test, not in `forward`. Explain → 0 graph breaks for `energy` and for
the training step is a gate of this spec.

## Acceptance (of the design's implementation, before any training)

1. With tables set from the labels instead of predicted (MBIS values, Hessian-derived bonded
   values), `price` reproduces the prototype numbers of `general-ff-02` — the form is right
   independently of any network.
2. Symmetry tests: permutation of equivalent atoms, rigid motion, mirror image (energy equal).
3. Each head overfits a 64-molecule set to the label noise floor (bounded, CPU).
4. 0 graph breaks; static shapes.
5. Every profile of `general-ff-03` runs on predicted tables and reports contract-5 numbers.

Only after 1–5 does the production-training checklist apply.

## Open points I decided, for the operator to overrule

| Decision | Why | Cost if wrong |
|---|---|---|
| Graph-only encoder first | parameters are then a true force field, exportable to any engine | conformation-dependent multipoles (the measured ×2 ESP error) stay out until version 1 |
| Charges by bond increments, not EEM | exact conservation without a solve; locality | long-range charge transfer in zwitterions / conjugated ions is limited to the encoder's receptive field |
| `K` and damping not predicted until dimer data exist | a parameter without identifying data is noise | the first version's short range rests on per-element constants |
| New network, Rondo left as it is | Rondo is built from a molpy `ForceField` and a style switch; bending it to this form would couple the two | two models to maintain until Rondo is retired |
