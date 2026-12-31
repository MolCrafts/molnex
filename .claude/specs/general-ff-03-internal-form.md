# general-ff-03: the internal form and the contracts around it

| Field | Value |
|---|---|
| Opened | 2026-12-05 |
| Status | design, awaiting operator review; no code written against it yet |
| Source | operator rulings 2026-12-05: "the internal form is our own design"; "ByteFF may be consulted, but our own engineering rules are followed: extensible and decoupled; design the specification first, then the trainable network"; "all the code goes into molnex, it is experimental; molpy only provides I/O"; "no MD, numerical equivalence only" |
| Supersedes | the framing of `general-ff-01` as "ByteFF-26 → target": a Class-I field under AMBER conventions is one *target*, not the source. The charter's ownership rows that put styles and projection in molpy / molrs |
| Next | `general-ff-04-network` (the trainable network on this form) |

## What this spec fixes

1. The **contracts** between five parts that must not know each other: interaction, parameter
   schema, head, encoder, projection.
2. The **internal form, version 0**: which interactions it has, their equations, parameters,
   units, bounds, and which data identify each parameter.
3. The **rule for extending** the form and the **acceptance** of a projection.

ByteFF-26 appears in this chain in two roles only: an external baseline
(`molzoo.byteff.ByteFF`), and a supplier of numbers for a test when no trained internal-form
parameters exist. It defines neither the form nor its conventions.

## Parts and what each may know

```
encoder ──EncoderFeatures──▶ heads ──tables──▶ interactions ──energy──▶ Derivative
                               ▲                    ▲
                        parameter schema ───────────┘
                               │
                        projections ──target tables──▶ target interactions (equivalence)
                                                   └──▶ molpy I/O (engine files)
```

| Part | Package | Knows | Must not know |
|---|---|---|---|
| Interaction | `molpot.potentials` | its equation, its parameter schema, the batch schema | networks, other interactions, targets |
| Parameter schema | `molpot.potentials` (declared on the interaction) | names, row namespace, shape, unit, bounds, row symmetry | how a value is produced or consumed |
| Head | `molpot.classical` | `EncoderFeatures`, a schema | which interaction owns the schema, which encoder ran |
| Encoder | `molrep.encoders` | the molecular graph | every part to its right |
| Form | `molpot.potentials.Potentials` | which interactions are summed | — |
| Network | `molzoo.<name>` | encoder + one head per schema + the form | targets, projections |
| Projection | `molpot.projection` | the schemas of its source and target interactions | networks, training, engines |
| Engine files | `molpy.io` | a target field as molpy data | everything above |

One-way dependency is unchanged: `molix` ← `molrep` ← `molpot`; `molzoo` on top.

### Contract 1 — interaction

An interaction is an `nn.Module` in `molpot.potentials` with:

- `style: ClassVar[str]` — its key (`"bond:morse"`), unique in the `@register` registry;
- `parameters: ClassVar[tuple[Parameter, ...]]` — its schema (contract 2);
- `forward(frame, **params) -> (B,)` and `atom_energy(frame, **params) -> (N,)`;
- constructor arguments = what is fixed about the form (cutoff, Coulomb constant, special
  weights), never parameters a network predicts.

This is today's `BondedPotential` / `PairPotential` plus the declared schema. An interaction is
constructed directly (`SlaterMultipole(cutoff=…, special=…, coulomb=…)`); `from_style` exists
only on interactions that are also a molpy style, i.e. the targets. The form is
`Potentials({style: interaction, …})` — the existing container, built without a molpy
`ForceField`.

Energy only: forces, virial and Hessians come from `molix.autograd.Derivative`. Every
interaction traces with 0 graph breaks; a compile test accompanies each.

### Contract 2 — parameter schema

```python
@dataclass(frozen=True)
class Parameter:
    name: str                    # "r0"
    rows: str                    # namespace whose rows it has: atoms | bonds | angles | propers | impropers
    shape: tuple[int, ...]       # trailing shape per row, () for a scalar
    unit: str                    # pint string, e.g. "angstrom"
    lower: float | None          # open bounds; None = unbounded on that side
    upper: float | None
    reversal: int                # +1 / −1: sign under reversing the row's atom order; 0 = no reversal symmetry
```

The schema is the single description of a parameter. Heads take their output size, bound map
and symmetry from it; projections take units from it; the table written to the frame is
`frame[rows, name]`. Nothing else restates a bound or a unit.

No parameter has `rows = "pairs"`: a quantity per atom pair is produced inside the interaction
from per-atom parameters by a *physical* combination (density overlap, Slater–Kirkwood), not
predicted on 68 pairs per atom. A mixing rule in the conventional sense is a property of
targets.

### Contract 3 — head

`Head(schema, feature widths, dtype)`: `(EncoderFeatures, frame) -> {name: tensor}`. One head
class per **row kind** (atom, bond, angle, proper, improper), not per interaction: it builds
the row's feature from `EncoderFeatures` with the symmetry the row needs (the existing
`SymmetricHead` machinery), and maps the raw output into each parameter's bounds (`TanhWindow`
for two-sided, `ExpAround` for one-sided, identity for none). Adding an interaction whose
parameters sit on existing row kinds adds **no** head code.

Two constrained quantities need a head of their own because the constraint is not a bound:
total charge (contract 5 of `general-ff-04`) and the traceless quadrupole.

### Contract 4 — projection

```python
class Projection(abc.ABC):
    source: ClassVar[tuple[str, ...]]     # internal styles it reads
    target: ClassVar[tuple[str, ...]]     # target styles it writes
    def project(self, frame, tables) -> tuple[Tables, Residual]: ...
```

- operates on parameter tensors of one molecule; host-side, not a hot path;
- reads only the tables of its `source` styles; returns only tables of its `target` styles;
- returns its own residual, in the units of the quantity it fitted; decides nothing;
- is never differentiated through and never feeds back into training.

A **profile** (`gaff2`, `opls-aa`, `charmm`, `amoeba`, …) is data: the target `Potentials` and
the ordered projections that fill it. The caller composes; there is no `project_all`.

Existing code that already has this shape: `PointMultipoleFit` (internal electrostatics →
point charges / + dipoles), `MixingFit` (pair σ → per-atom σ under a rule). `OneFourFold` is
demoted to an optional first-order approximation valid for small 1-4 differences (measured:
opls-aa 0.12 kcal/mol, weight-1 conventions 0.94, worse than doing nothing).

### Contract 5 — acceptance of a projection: numerical equivalence

For internal form `F`, profile `P`, molecule set `M` and geometry set `G(m)`:

```
ΔE(m) = RMS_g [ (E_P − E_F)(g) − mean_g ]        ΔF(m) = RMS_{g,atoms} |F_P − F_F|
```

reported per profile as mean / median / max over `M`, **beside the profile's own floor**: the
same numbers for the best field the profile's functional form can hold (a direct least-squares
fit on `G`). A projection is accepted when it is at the floor within a stated factor; the
floor itself is the price of the target form and is reported, not hidden. No MD, no liquid
properties, no engine run is part of acceptance; an engine file is checked by single-point
energy against the target `Potentials`.

`G(m)` is declared per interaction family: bonded — displaced geometries and torsion scans;
intermolecular — dimers over contact distances 0.8–1.5 of the van der Waals sum.

## The internal form, version 0

Design rule: every non-bonded interaction is a functional of **one** atomic density model, so
that no convention (mixing rule, 1-4 scale, pre-polarization) is needed to make the pieces
consistent. Conventions exist only in targets.

### Non-bonded

All four are priced on every pair beyond 1-3; **1-4 pairs at full weight** (special weights
`(0, 0, 1)`). A 1-4 scale is a target convention that compensates for point charges at short
range; with penetration in the form there is nothing to compensate.

| Interaction | Energy | Per-atom parameters | Data that identify them |
|---|---|---|---|
| `pair:slater/multipole` (exists) | nuclei + Slater shells + point μ + point Θ, `general-ff-02` | `Z` (fixed), shell populations `N_s`, inverse widths `k_s`, local-frame `μ` (3), `Θ` (5) | MBIS, 430 906 molecules, direct regression |
| `pair:thole/induction` | induced dipoles `μ_ind = α E`, Thole-damped mutual coupling, field from the internal permanent form | `α` (isotropic) | MBIS volume: `α = α_free (V/V_free)` (Tkatchenko–Scheffler); additive error +6.6 % measured |
| `pair:overlap/repulsion` | `E = K_i K_j S_ij² / r`, `S_ij` the overlap integral of the two valence shells (closed form, same exponents as the electrostatics) | `K` | **dimer energies — not on this machine** |
| `pair:tt/dispersion` | `E = −f_6(b_ij r) C6_ij / r⁶`, Tang–Toennies damping, `C6_ij` by Slater–Kirkwood from `C6_i, α_i`, `b_ij` from the shell widths | `C6` | MBIS volume: `C6 = C6_free (V/V_free)²`; damping needs dimers |

References: Verstraelen et al., JCTC 12, 3894 (2016) (MBIS); Thole, Chem. Phys. 59, 341
(1981); Rackers & Ponder, J. Chem. Phys. 150, 084104 (2019) (overlap repulsion); Tang &
Toennies, J. Chem. Phys. 80, 3726 (1984); Tkatchenko & Scheffler, PRL 102, 073005 (2009).

Not in version 0: charge transfer, anisotropic repulsion, C8 / three-body dispersion,
anisotropic polarizability, geometry-dependent multipoles (measured cost of a rigid local-frame
multipole: ESP error ×2 after a torsion turn — the first candidate for version 1).

### Bonded

| Interaction | Energy | Parameters (row) | Data that identify them |
|---|---|---|---|
| `bond:morse` | `D [1 − e^{−a (r − r0)}]²` | `D > 0`, `a > 0`, `r0` (bonds) | `r0`, `k = 2Da²`: Hessian sets; the anharmonicity `a` alone: off-equilibrium forces (torsion-scan frames, relaxations) |
| `angle:quartic` | `k2 Δ² + k3 Δ³ + k4 Δ⁴`, `Δ = θ − θ0` | `k2 > 0`, `k3`, `k4 ≥ 0`, `θ0` (angles) | Hessians (`k2`, `θ0`); off-equilibrium forces (`k3`, `k4`) |
| `angle:cross` | `k_bb Δr₁ Δr₂ + k_ba (Δr₁ + Δr₂) Δθ` | `k_bb`, `k_ba` (angles); reads `r0`, `θ0` of its bonds and angle | off-diagonal Hessian blocks |
| `dihedral:fourier` | `Σ_{n=1}^{6} a_n cos nφ` | `a_n` (propers, shape `(6,)`) | torsion scans |
| `improper:distance` | `k d²`, `d` the height of the centre above the plane of its three neighbours | `k ≥ 0` (impropers) | Hessians |

Decisions inside this table:

- **No sine terms** in `dihedral:fourier`. A sine coefficient changes sign under mirror
  reflection; a network fed the covalent graph gives a molecule and its mirror image the same
  parameters, so the coefficient is zero by construction. It is admitted together with a
  chirality-aware feature, not before.
- **Morse, not quartic**, for bonds: bounded below for every parameter value in its bounds, so
  a network output can never produce an energy that falls to −∞.
- `angle:quartic` requires `k4 ≥ 0` for the same reason (and `k3² < (32/9) k2 k4` when
  `k3 ≠ 0`, enforced by the head's parameterisation, not by a check).
- Bonded and non-bonded are **not** separately fitted to the same quantity: the torsion series
  is what remains after the full-weight 1-4 non-bonded energy. That coupling is the form's, and
  it is why a projection onto a scaled-1-4 target must refit the torsions (a `Projection` with
  `source = (non-bonded styles, "dihedral:fourier")`).

### What each target loses (the residual a profile's floor will show)

| Internal | Class-I targets (AMBER / GAFF / OPLS / CHARMM / GROMOS) | Polarizable targets (AMOEBA-like) |
|---|---|---|
| shells (penetration) | folded with repulsion and dispersion into the target's pair term, fitted over the contact range | same, into 14-7 |
| μ, Θ | charges refitted to the ESP (`PointMultipoleFit`): 1.31 kcal/(mol·e) at 1.6 vdW | kept (exact) |
| induction | removed by rule (`gas` or `prepolarized`) | kept; Thole parameters mapped |
| Morse / quartic / cross | harmonic: exact at second order | same |
| Fourier to n = 6 | periodic: exact; OPLS: n ≤ 4, fitted | same |
| full-weight 1-4 | the profile's scale or 1-4 table, torsions refitted | same |

## Extending the form

A new interaction is admitted when all of these exist: (1) the paper and the equation in its
module docstring; (2) its `Parameter` schema with bounds; (3) the dataset that identifies each
parameter — a parameter no data identify is not predicted; (4) tests: symmetry, a closed form
against an independent route, 0 graph breaks; (5) for every existing profile, either a
`Projection` that takes it or the statement that the profile drops it with the measured
residual. No existing interaction, head or projection is edited to admit it; if one must be,
the contract is wrong and this spec is revised first.

## Debts and gaps found while writing this (named, not hidden)

| # | What | Where | Disposition |
|---|---|---|---|
| 1 | Head construction is an `if` chain over style strings | `molzoo/rondo/model.py:746` `_new` | not reused; contract 3 replaces it for the new network. Rondo itself is left as the ByteFF-form model |
| 2 | Local frames are z-then-x only; an atom with equivalent neighbours needs bisector / three-fold frames or its predicted moments break the molecule's symmetry | `molpot/potentials/elec/local_frame.py` | blocks `general-ff-04`'s multipole head; first implementation item |
| 3 | Free-atom polarizability and C6 tables unverified against the literature | prototype `polar.py` | must be checked against Schwerdtfeger & Nagle 2018 / Chu & Dalgarno 2004 before either interaction lands |
| 4 | No dimer energies on this machine: `K` and the dispersion damping are unidentified | data | ask MolHub for a dimer set; until then both are fitted only for the *projection* tests, and the network does not predict them |
| 5 | Existing `Polarization` is in eV and takes its field from point charges | `molpot/potentials/polarization.py` | replaced by `pair:thole/induction` on the internal field |
| 6 | `general-ff-01` evidence is a Class-I → Class-I convention change, not a projection of this form | spec 01 | kept as evidence for `MixingFit` / `OneFourFold`; re-scored under contract 5 once the form exists |

## Order of implementation (after review)

1. `Parameter` + schema on the existing interactions; heads by row kind (contracts 2, 3).
2. Symmetric local frames (gap 2).
3. `pair:thole/induction`, `pair:overlap/repulsion`, `pair:tt/dispersion`; bonded interactions.
4. `Projection` base, the equivalence measure (contract 5), profiles `gaff2`, `opls-aa`,
   `charmm` re-expressed on it.
5. `general-ff-04`: the network.
