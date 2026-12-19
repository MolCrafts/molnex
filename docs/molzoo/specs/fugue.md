# Fugue — implementation contract

Fugue is MolCrafts' learnable Class-I force field. A covalent-graph encoder
reads one molecule's bond graph and predicts every parameter of a fixed set of
LAMMPS styles; molpot prices those styles at the molecule's conformers. The
parameters are a function of the graph only: every conformer of a molecule is
priced with the same numbers.

Code: `src/molzoo/fugue/` (`spec.py`, `potential.py`). Batch:
`molix.data.conformer_store.ConformerStore`. Objective:
`molix.core.losses.conformer.ConformerObjective`.

## References

- Zheng, T. et al. "Data-driven parametrization of molecular mechanics force
  fields for expansive chemical space coverage." *Chem. Sci.* 2025.
  arXiv:2408.12817. Reference implementation `ByteDance-Seed/byteff2@v1.1.0`
  (encoder `model/graph_block.py`, bonded heads `model/ff_layers/mm_bonded.py`,
  charges `model/ff_layers/mm_nonbonded.py`).
- Wang, Y. et al. "End-to-end differentiable construction of molecular
  mechanics force fields." *Chem. Sci.* 2022, 13, 12016. arXiv:2010.01196.
- Rappé, A. K. et al. "UFF, a full periodic table force field for molecular
  mechanics and molecular dynamics simulations." *J. Am. Chem. Soc.* 1992,
  114, 10024. Table 1 (`x_I`, `D_I`): the Lennard-Jones prior.
- Cornell, W. D. et al. *J. Am. Chem. Soc.* 1995, 117, 5179: the 1-4 scaling
  (LJ ½, Coulomb 1/1.2).
- Zheng, T. et al. "Bridging Quantum Mechanics to Organic Liquid Properties via
  a Universal Force Field." arXiv:2508.08575 (2025), ByteFF-Pol. Reference
  implementation `ByteDance-Seed/byteff2@v1.1.1` (`model/ff_layers/mm_tspol.py`:
  `PreExp6Pol`, `Exp6Pol`, `PolarizationSolver`): the polarizable term set.
- Tkatchenko, A. & Scheffler, M. *Phys. Rev. Lett.* 2009, 102, 073005: the
  free-atom α₀, C6₀, R₀ and the volume scaling.
- Thole, B. T. *Chem. Phys.* 1981, 59, 341; Ren, P. & Ponder, J. W. *J. Phys.
  Chem. B* 2003, 107, 5933: the damped induced dipoles.

## 1. Inputs

One molecule is a MolPy graph with explicit hydrogens and its conformers.
Per atom: `Z`, `formal_charge`, `ring_connectivity` (ring bonds at the atom),
`min_ring_size` (smallest ring ≤ 8 through the atom, 0 outside), `equi_index`
(the atom's topological symmetry class, named by its first member). Per bond:
`bond_type` (1 single, 2 double, 3 triple, 4 aromatic) and `in_ring`. The
valence lists are MolPy's `generate_topology` angles, propers and impropers
(centre first). A proper is `linear` when its second or third atom is a
linear centre (`molpy.perceive.perceive_linear_dihedrals`). Per conformer:
positions (Å), the reference energy (kcal/mol) and forces (kcal/(mol·Å)).

The nonbonded list of a molecule is every unordered atom pair `i < j` at
topological distance ≥ 3: relation 3 for 1-4 pairs, 0 beyond. 1-2 and 1-3
pairs are not listed (their weight is 0 in both styles).

## 2. Batch layout

A batch holds `B` molecule slots and `K` conformer slots per molecule. Each
molecule slot is padded to `A` atom rows (`A ≥ n_max + 4`; the last four rows
of every slot include at least four ghosts) and to fixed per-molecule
capacities of bonds, angles, propers, impropers and pairs. All shapes are
static: one compiled graph serves every step.

```
TensorDict
├── topology            molecule level, B·A atom rows
│   ├── atoms  (B·A)    Z, formal_charge, ring_connectivity, min_ring_size, equi_index, batch, mask
│   ├── bonds  ()       bond_index (2, B·Mb), bond_type, in_ring, mask
│   ├── angles (B·Ma)   atomi, atomj, atomk, mask
│   ├── propers (B·Mp)  atomi … atoml, linear, mask
│   ├── impropers (B·Mi) atomi (centre) … atoml, mask
│   └── graphs (B)      mask
├── atoms   (B·K·A)     pos, batch (= b·K + k), mask, forces_ref
├── bonds / angles / propers / impropers   the topology rows, offset to conformer (b, k)
├── pairs   (B·K·P)     pair_index (E, 2), relation
└── graphs  (B·K)       energy_ref, mask, molecule
```

Conformer slot `(b, k)` owns atom rows `(b·K + k)·A … (b·K + k + 1)·A − 1`;
its valence and pair rows are the molecule's rows with that offset, in the
same order, so a per-term parameter of the topology broadcasts to the
conformer rows by `view(B, M) → expand(B, K, M)`.

Ghost rows: `Z = 1`, `mask = False`, and four ghosts per slot at fixed,
non-degenerate positions (a unit staircase 100 Å from the origin). A dead
bond joins ghosts 0–1, a dead angle 0–1–2, a dead proper or improper 0–1–2–3,
so no dead term has a zero-length or collinear geometry (the gradient of
`‖x‖` at 0 is NaN even when the term's weight is 0). A dead pair is the
self-loop `(g0, g0)`, which `PairPotential` never prices (`i < j` only).
Dead conformer slots (a molecule with fewer than `K` conformers) repeat a
live conformer and carry `graphs.mask = False`.

## 3. Encoder

`molrep.encoders.covalent_graph.CovalentGraphEncoder` (the reference
`Graph2DBlock`): element, degree, formal charge, ring connectivity and
smallest-ring embeddings → atom MLP; ring and bond-order embeddings → bond
MLP; both averaged over symmetry classes; `n_layers` edge-augmented attention
layers on the directed bond graph; jumping-knowledge concatenation. Output:
atom features `x (B·A, width)` and bond features `e (B·Mb, edge_dim)`. Reads
no position.

## 4. Energy

`E(conformer) = E_bond + E_angle + E_proper + E_improper + E_LJ + E_coul`, in
kcal/mol, each priced by the molpot style of the same name.

| term | molpot style | energy | parameters |
|---|---|---|---|
| bond | `bond:harmonic` | `K (r − r₀)²` | `K`, `r₀` per bond |
| angle | `angle:harmonic` | `K (θ − θ₀)²` | `K`, `θ₀` (deg) per angle |
| proper | `dihedral:periodic` | `Σₙ₌₁⁴ kₙ [1 + cos(nφ − δₙ)]`, `δₙ = 0°` odd, `180°` even | `k₁…k₄` per proper |
| improper | `improper:cvff` | `K [1 + d cos(nφ)]`, `d = −1`, `n = 2` | `K` per improper |
| LJ | `pair:lj/cut` | `w · 4εᵢⱼ[(σᵢⱼ/r)¹² − (σᵢⱼ/r)⁶]` | `σ`, `ε` per atom |
| Coulomb | `pair:coul/cut` | `w · kₑ qᵢqⱼ / r` | `q` per atom |

Mixing is Lorentz–Berthelot (`σᵢⱼ` arithmetic, `εᵢⱼ` geometric). `w` is 1
beyond 1-4 and the 1-4 weight on relation 3: ½ for LJ, 1/1.2 for Coulomb. No
cutoff (`r < ∞`): every listed pair of the molecule is priced. `kₑ` is
`molpot.potentials.elec.prefactors.kcalmol_A` (332.0637 kcal·Å/(mol·e²)).

### 4.1 Bonded heads (`molpot.classical` trunks, Fugue output maps)

`BondHarmonic`, `AngleHarmonic`, `DihedralPeriodic`, `ImproperCvff` supply
the reference `PreMMBonded` trunk. A term's input is the concatenated atom and
bond features of its own atoms and bonds in every ordering that names the
same term (a bond and its reverse; an angle and its reverse; a proper and its
reverse; the three legs of an improper). One MLP reads each ordering, the
results are summed (permutation invariant by construction), a second MLP and
one MLP per parameter follow. The last layer of every parameter MLP starts at
zero, so `raw = 0` and every parameter starts on its reference.

Fugue replaces the reference's output window
(`clamp(20 · tanh(raw) · std + mean)`, GAFF2 statistics): a gain of 20 lets one
optimiser step move `r₀` by half an ångström, the failure Rondo met. Each
parameter is instead a bounded map around a physical reference with a small
gain (`FugueHeadsSpec`):

| parameter | map | reference | window | gain |
|---|---|---|---|---|
| bond `r₀` | `ExpAround` | `r_cov,i + r_cov,j` (molpy `Element.covalent`, Cordero 2008) | `[0.78, 1.28] ×` | 0.05 |
| bond `K` | `ExpAround` | 350 kcal/(mol·Å²) | `[1/8, 8] ×` | 0.5 |
| angle `θ₀` | `LogisticInterval` | 109.47° | `[50°, 180°]` | 0.3 |
| angle `K` | `ExpAround` | 60 kcal/(mol·rad²) | `[1/8, 8] ×` | 0.5 |
| proper `kₙ` | `SymmetricBound` `6 tanh(raw/6)` | 0 | `[−6, 6]` kcal/mol | 1 |
| improper `K` | `ExpAround` | 1.1 kcal/mol | `[1/32, 16] ×` | 0.5 |

A proper through a linear centre has `k = 0`; only C and N centres carry an
improper. The reference's hypervalent patch (constant bonded parameters on a
P or S with ≥ 5 bonds) is dropped: the windows above are wide enough for
those bonds and the patch would freeze terms the data can price.

### 4.2 Charges (`BondChargeCorrection`)

Every bond moves `b = c · tanh(out(pre([xᵢ, e, xⱼ]) − pre([xⱼ, e, xᵢ])))`
from `j` to `i`, with `c = charge_transfer_max = 1 e` (the reference's
`tanh_output`). `b` is antisymmetric in
the bond's direction, so the total charge equals the total formal charge
exactly, at every parameter value; the output bias of `pre` cancels in the
difference and is not a parameter. `out`'s last layer starts at zero, so the
starting charges are the formal charges averaged over symmetry classes (0 for
the neutral molecules of the pre-trial). Charges carry no label; they are
latent and trained by the energy and force loss only.

### 4.3 Lennard-Jones (`LJHead`)

`σ = σ⁰_Z · exp(bend(0.1 · rawσ))`, `ε = ε⁰_Z · exp(bend(rawε))`, saturating
inside `σ ∈ [0.7, 1.4] σ⁰`, `ε ∈ [1/8, 8] ε⁰` (`ExpAround`). The output layer
of each MLP starts at zero, so the model starts on the prior. The prior is per
element from UFF: `σ⁰ = x_I / 2^{1/6}`, `ε⁰ = D_I` (Rappé 1992, Table 1),
held in `Fugue` as a constant buffer indexed by `Z`.

| element | H | B | C | N | O | F | Si | P | S | Cl | Br | I |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `x_I` (Å) | 2.886 | 4.083 | 3.851 | 3.660 | 3.500 | 3.364 | 4.295 | 4.147 | 4.035 | 3.947 | 4.189 | 4.500 |
| `D_I` (kcal/mol) | 0.044 | 0.180 | 0.105 | 0.069 | 0.060 | 0.050 | 0.402 | 0.305 | 0.274 | 0.227 | 0.251 | 0.339 |

The training objective adds an L2 penalty on `log(σ/σ⁰)` and `log(ε/ε⁰)` (the
unconstrained coordinates of the window) so weakly identified nonbonded
parameters return to the prior where the data say nothing.

### 4.4 Polarizable terms (`PolarizableHead`, ByteFF-Pol form)

With `vdw = "exp6"` the LJ term is replaced, and polarization and charge
transfer can be added:

| term | molpot style | energy | parameters |
|---|---|---|---|
| repulsion | `pair:rep/exp` | `w [εᵢⱼ exp(λᵢⱼ(1 − r/r*ᵢⱼ)) + (s_rep/r)¹²]` | `ε_rep`, `λ_rep`, `r*` per atom |
| dispersion | `pair:disp/damped` | `−w C6ᵢⱼ / (s_disp r*ᵢⱼ⁶ + r⁶)` | `C6`, `r*` per atom; `s_disp` learnable |
| polarization | `pair:induced/thole` | `−½ kₑ Σᵢ μᵢ·Eᵢ`, `(α⁻¹ − T)μ = E` | `α` per atom, `q`; Thole `a` learnable |
| charge transfer | `pair:ct/exp3` | `−w εᵢⱼ r⁻⁴ exp[−(λᵢⱼ r / r*ᵢⱼ)³]` | `ε_ct`, `λ_ct`, `r*` per atom |

Energy-like parameters mix geometrically, radii arithmetically. The 1-4
weight of repulsion and dispersion is `lj_14`; charge transfer prices no pair
closer than 1-5. The permanent field `E` is weighted by `(0, 0, induction_14)`
over 1-2/1-3/1-4 and whole beyond; the dipole coupling `T` acts between every
two atoms of a graph with the Thole damping `λ₃ = 1 − e^{−a u³}`,
`λ₅ = 1 − (1 + a u³) e^{−a u³}`, `u³ = r³/√(αᵢαⱼ)`, and the `3A × 3A` system of
each graph is solved directly (`torch.linalg.solve`), which is exact and
differentiable to second order (force training).

`PolarizableHead` predicts one effective-volume ratio `v ∈ [0.25, 2]` per atom
and scales learnable per-element free-atom tables (Tkatchenko–Scheffler,
byteff2's exponents): `α = α₀ v^{4/3}`, `C6 = C6₀ v²`, `r* = R₀ v^{4/21}`; and
`ε_rep`, `λ_rep`, `ε_ct`, `λ_ct` in bounded windows around constants (6 kcal/mol,
10, 1 kcal·Å⁴/mol, 1). No MBIS volume or charge labels: the parameters are
latent, fitted to energies (and, later, interaction-energy components).

### 4.5 Term sets (`FugueSpec.modes`)

`FugueTerms(vdw, polarization, charge_transfer)` names one set of terms;
bonded terms and the permanent charges are always on. `FugueSpec.modes` lists
the sets one network serves: the model carries the heads and styles of all of
them, and `Fugue(spec, terms=i)` prices `modes[i]`, a choice made at
construction (each set compiles to its own static graph). `Fugue(spec,
terms=j, share=model)` adopts `model`'s modules, so one set of weights is
trained and evaluated under every set. With more than one set, a learned
embedding of the set (zero at start) is added to the atom features read by the
charge and non-bonded heads: under coul-only the same network gives effective
fixed charges and their LJ, under ByteFF-Pol permanent charges and
polarizabilities. The bonded heads do not read it: the bonded terms are shared
by every set. A single-set spec builds no embedding, so its state dict is the
coul-only model's.

## 5. Parameters once per molecule

`Fugue.energy` runs the encoder and every head on the topology rows only
(`B·A` atoms, `B·M` terms), then broadcasts each parameter to the `K`
conformers by `expand` (no copy in the forward, a sum in the backward) and
hands it to the style's `graph_energy(frame, **params)`. No encoder output
or parameter is cached across steps.

## 6. Outputs

`Fugue.forward` is `Derivative(self.energy, wrt=("atoms.pos",))`: it writes
`graphs.energy (B·K)` and `atoms.forces (B·K·A, 3) = −∂E/∂pos`. The energy also
writes each non-bonded term's graph energy (`graphs.energy_coulomb`,
`energy_lj` or `energy_repulsion`, `energy_dispersion`, and
`energy_polarization`, `energy_charge_transfer` when priced) and the predicted
parameters on the topology (`topology.atoms.charge` and those of the priced
van der Waals form: `sigma`, `epsilon`, `sigma_ref`, `epsilon_ref`, or
`volume_ratio`, `alpha`, `c6`, `r_star`, `eps_rep`, `lam_rep`, `eps_ct`,
`lam_ct`) for the prior and for diagnostics. Labels live at `graphs.energy_ref` / `atoms.forces_ref`, never at
the predicted keys.

## 7. Symmetries

Translation and rotation invariance: every term reads distances, angles and
dihedrals only. Permutation equivariance: the encoder is a message-passing
network on the bond graph and every bonded head pools over the orderings of
its term. Charge conservation: exact (§4.2). Parameters are identical across
the conformers of a molecule by construction (§5).

## 8. Compile

`Fugue.forward` compiles with `torch.compile(fullgraph=True)` and zero graph
breaks; `tests/test_molzoo/test_fugue/test_potential.py` explains it. Every
shape is a batch capacity; no `.item()`, no boolean-mask indexing, no branch
on a tensor value.

## 9. Crosswalk

| piece | ByteFF (reference) | general_ff (in tree) | Fugue |
|---|---|---|---|
| encoder | `Graph2DBlock`, trained | `PointEncoder`, frozen, not a module | `CovalentGraphEncoder`, trained from random init |
| bonded parameters | `PreMMBonded` heads | Gram fit on frozen features | the reference heads (`molpot.classical`) |
| charges | BCC from formal charges | separate electrostatics fit | BCC from formal charges, latent |
| LJ | σ, ε regressed to GAFF2 type labels | tabulated | `LJHead` around per-element UFF, L2 prior, no labels |
| training | four stages (charges, Hessian, torsion, relaxation) | closed-form least squares | one joint stage on relative energies and forces |
| conformers | one graph per conformer | — | parameters once per molecule, broadcast to K conformers |
| polarizable form | separate model (ByteFF-Pol), trunk frozen, non-bonded layers retrained | — | the same network, term set chosen per model (§4.5) |

## 10. Known deviations

- The LJ prior is per element (UFF), not per GAFF2 atom type: the brief
  forbids old parameter tables; an element constant from the literature is
  allowed as a prior centre.
- No 1-2/1-3 pair rows: both styles weight them 0 under this force field.
- No cutoff: molecules are isolated and ≤ 80 atoms.
- One joint training stage on energies and forces; no Hessian, MBIS or
  torsion-only stage.
- Bonded output maps: bounded maps around physical references with small
  gains (§4.1) instead of the reference's `TanhWindow` on GAFF2 statistics;
  the hypervalent patch is dropped.
- Polarizable terms (§4.4) against byteff2 v1.1.1: the repulsion's factor 6 is
  absorbed into `ε_rep`; the induced-dipole self term is excluded (byteff2
  clamps `r` to 1e-3 Å on the diagonal, adding `a/αᵢ` to `α⁻¹`); the Thole
  damping uses the atoms' own `α`; charge transfer prices intramolecular
  pairs from 1-5 (byteff2 from 1-6); `s_disp` and `a` are learnable.
