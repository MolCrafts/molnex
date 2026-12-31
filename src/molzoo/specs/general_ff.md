# Offline classical parameterization

[`molzoo.general_ff`](../general_ff/) turns a fixed molecular graph into a static
table. The MD engine consumes the table with zero network calls per step. The
[release instructions](../../../benchmarks/general_ff/engineering/USAGE.md)
cover CLI input formats, deployment and checks. The
[results](../../../benchmarks/general_ff/engineering/README.md) distinguish
numerical agreement, throughput and the limits of the validation set.

## MolFF

The MolHub coordinate for this research pretest is
`model:molcrafts/molff@v0.1.0-pre.1`. Use the `weights` file with the matching
`network` revision. The checkpoint format identifier is retained so existing
weights and tables stay valid.

Use a single local `base.pt` with the shared width-64 readout. The loader checks
the pinned file digest before deserialization. No target, data source or
conformation is passed to parameter generation.

```python
from molzoo.molff import load_base

model = load_base("base.pt")
table = model.compile({"ethanol": "CCO", "water": "O"})
mapped, graph, coefficients = model.predict("CCO")
```

The checkpoint carries the full graph encoder, one valence readout and the LJ
table. Each graph gets its own coefficients from those same weights. Geometry
is used to evaluate or render a compiled table. The neutral, fixed-topology
domain below still applies. The trial did not clear the accuracy threshold for
production use. Weights and reference data are distributed separately.

## Historical release and training interfaces

| Object | Inputs | Result |
| --- | --- | --- |
| `Parameterizer(kit, atom_limit=1024, batched=False)` | Directory with the classical models and compact weights | CPU session with lazily authenticated weights |
| `build(request, target, calibration=...)` | Named SMILES, one `Target`, optional ensembles | One `molnex.classical.1` dictionary |
| `build_many(request, targets, calibration=...)` | Unique targets in output order | Independent tables keyed by `Target` |
| `render.PreparedTable(table)` | A classical table with topology and parameters | A snapshot with reusable geometry checks and term types |
| `prepared.render(poses, steps=0, forces=False)` | Instances with one-based map, atomic number and Cartesian coordinates | LAMMPS input strings for this cluster |
| `contacts.evaluate(prepared, poses, core, forces=False)` | Internal profile, at least two instances, `lj` or `inner` | Vacuum intermolecular energy and optional atomic forces |
| `training_samples(request, labels)` | One `Labels` per template | Ordered mapping of reusable force and energy statistics |
| `fit.Trainer(samples, model, config=...)` | In-memory samples and optional initial bonded readout | Local AdamW fit with `step`, `save` and `resume` |
| `build_candidate(request, model)` | An experimental readout, e.g. from `fit.load_readout(path)` | Marked internal table with the readout tensor digest |
| `electrostatics.Electrostatics(kit)` | Separate compact model session | `plan`, `build` and `build_many` for isolated permanent electrostatics |

A session belongs to one worker. Replace the session when switching releases.
Each request owns all per-molecule arrays and geometry caches. Reading and
rendering a saved table requires MolPy and NumPy. Torch and SciPy are loaded
only on code paths that need them.

```python
from molzoo.general_ff import Parameterizer, Target

compiler = Parameterizer(kit)
request = {"templates": {"ethanol": "CCO", "water": "O"}}
outputs = compiler.build_many(request, (Target(), Target("joint"), Target("spice", "opls-aa")))
table = outputs[Target()]
```

## Chemistry and atom order

MolPy reads SMILES or a single 3D SDF record, assigns aromaticity, adds missing
hydrogens, checks valence and stereochemistry, and handles mapping, geometry,
ring membership, equivalent atoms and covalent paths. An explicit map must
include all hydrogens and be a bijection onto 1 through N. Unmapped input
receives row labels. Atom indices in tensors start at zero. Coordinates in poses
may be permuted when the map numbers and elements agree. Calibration and
supervision arrays must already follow the map. A same-element permutation
cannot be detected from atomic numbers alone.

Each classical template is a connected closed-shell graph with 2–80 explicit
atoms, zero formal charge **at every atom**, degree at most four and no isotope
labels. Allowed elements are H, B, C, N, O, F, Si, P, S, Cl, Br and I.
B, Si and some oxidized sulfur LJ types retain their initial values. Inspect
`uncalibrated_lj` per template. The supplied renderers target finite vacuum
clusters. A fresh geometry needs fresh box bounds and nonbonded cutoff.

## Compute order

1. Resolve each exact mapped SMILES once. Keep distinct names and per-name
   calibration ensembles. A shared scaffold never suffices for merging.
2. Use MolPy features for each disjoint batch. A whole graph takes precedence
   over the atom limit. The classical model uses relevant rings including
   tied minima. The isolated electrostatics model uses a minimum cycle basis.
3. Load common tensors and the required elemental columns once. Four
   message-passing layers produce the local state. Two context layers supply
   the effective charge correction. Signed bond transfers conserve total charge.
   A segmented mean ties equivalent sites.
4. Reuse the primary bonded readout across both `spice` and `joint`. The
   joint weights mix **linear coefficients** before any convention change.
   Apply profile-specific changes only after this step. Expand symmetry-tied
   paths to table rows at export.
5. Validate each pose even when the table and template repeat. MolPy tests
   close pairs with an axial sweep and a bounding-volume hierarchy on dense
   projections. The compatibility path uses the older MolPy neighbor API.
   Contact sums traverse the lower triangle in bounded tiles without truncating
   the physical interaction.

The default preserves the reference readout matrix sizes. With `batched=True`
the encoder projects atom features once per node and edge features once per
bond before expanding directed edges. The identity
`W [x_i, e_ij] = W_x x_i + W_e e_ij` applies **before** the nonlinearity.
The same split applies to charge transfer. Each readout uses one forward per
block and gathers its coefficient families back into graph order. Larger Gram
products can accumulate force rows by touched atom. These transformations may
change rounding. CPU autocast is disabled locally for FP32 readouts. Reduced
FP32 matrix precision raises an error without changing global settings.

## Force-field conventions

| Profile | Bonds | Proper harmonics | σ mixing | LJ 1–4 | Coulomb 1–4 |
| --- | --- | ---: | --- | ---: | ---: |
| `internal` | Morse | 6 | arithmetic | 0.5 | 2/3 |
| `gaff2` | harmonic | 6 | arithmetic | 0.5 | 1/1.2 |
| `opls-aa` | harmonic | 4 | geometric | 0.5 | 0.5 |

All three use harmonic angles, planar improper terms and geometric ε mixing.
Lengths are in Å, charges in e, energy in kcal/mol and angles on disk in
degrees. The converted forms are lossy approximations of the internal model.
Their names denote conventions and imply no official parameter provenance.
`inner` modifies only standalone contact evaluation.

The standard projection approximates Morse curvature and can compensate for
1–4 and harmonic changes. The experimental `moments` rule uses predicted
bond-length moments. The `separated` rule requires calibration and fits a
harmonic surrogate before the radial correction. Only harmonic profiles take
calibration coordinates. Use at least two valid frames per template, then
evaluate on other conformations.

Calibration shares derivatives, the target design and the Gram matrix across
compatible solves. It retains one target profile at a time. Long trajectories
are chunked with a cross-block mean correction to preserve one energy offset
per molecule. The default 128 MiB budget applies separately to the pair of
tall matrices and the estimated geometry workspace, with a minimum of one
frame. Square matrices, inputs, output arrays, native allocations and the
interpreter cost extra.

## Supervised readout fits

`Labels(z, x, e, f)` takes atomic numbers, positions of shape `(M,N,3)`,
energies of shape `(M,)` and **forces** of shape `(M,N,3)` in kcal/(mol·Å).
All frames must pass the structure checks. The net force and torque tests
retain norms ≤ 3 kcal/(mol·Å) and ≤ 20 kcal/mol respectively. At least five
retained frames per molecule are required.

With a unit constant appended to the predicted coefficients `c`, the Cartesian
force MSE is `cᵀ H c`. The relative energy MSE is `||U c||²` with centered,
normalized rows. The default per-molecule score is
`sqrt(force_mse + 1.55 * energy_mse + 25) - 5`. Average over molecules and
add 0.04 times the sum of the four family mean squared activations.
Public labels use FP64 statistics even for FP32 readouts to avoid cancellation
near a close fit. Lower-level `training.sample` also supports historical FP32
records. Sorted batches store Gram matrices by local widths in groups of four.
A single network forward still sees the complete batch.

The default trainer uses batches of 64, seed 140, fixed learning rate 0.0018,
AdamW with weight decay 0.0002 and gradient norm clipping at 8. All prepacked
batches must fit in RAM. Start from `compiler.initial_readout()` for a private
copy of the released SPICE model. Omitting the model uses a seeded new readout.
Training updates only the bonded head. Step metrics describe the batch before
the update. They are training diagnostics, with no guarantee of improvement on
other molecules or even monotonic decrease on a single batch.

Only load trusted local checkpoints. Resume verifies the sample digest,
ordering, architecture and AdamW slots. The checkpoint contains model and
optimizer state, configuration, completed steps and the sample digest. It
contains no coordinates or label arrays. Candidate exports carry
`experimental=true` and stay separate from frozen weights.

## Isolated permanent electrostatics

Use `electrostatics.MODES` for the twelve allowed combinations. The compiler
shares graph encoding, moment heads and response inputs within one request.
Only explicit mapped graphs are accepted. The maximum degree is six and
three-neighbor local axes of type `THREE` are excluded. Rank zero uses point
charges. Higher ranks require the matching MNX129 engine extension.
The optional motion coefficients describe intramolecular deformation.
Induced polarization, intramolecular electrostatic energy and integration are
outside this interface. The input window requires at least two instances, all
distances above 0.45 Å and below 22 Å, and intermolecular distances above
1.8 Å. Evaluate this branch independently of the complete classical table.
