# AGENTS.md

Project overview and binding conventions for anyone, human or agent, working in
this repository. Code comments cite sections of this file by heading.

## What this repo is

MolNex is a dict-first molecular machine-learning framework for potentials and
properties, in Python and PyTorch, with C++/CUDA operators and engine
interfaces. Four Python packages, one-way dependent:

| Package | Role |
|---|---|
| `molix` | Training and execution infrastructure: data, `Trainer`, autograd derivatives, MD driver, compile, deploy, export |
| `molrep` | Representation: generic embedding / interaction blocks, equivariant operators, encoders |
| `molpot` | Potentials: physics heads, classical style potentials, the `Potentials` collection, force-field IR |
| `molzoo` | Named networks (MACE, Allegro, PiNet2, …): spec → encoder → potential |

```
molix  ←  molrep  ←  molzoo
   ↑          ↖
   └──────────  molpot
```

`molix` ← `molrep` ← `molzoo` / `molpot`; `molpot` never imports `molzoo`. The
one documented exception: `molix.ff_export` imports `molpot.ir` and
`molpot.forcefield.container.ForceField` to write LAMMPS / OpenMM files.

## Where things live

```
src/molix/      autograd (Derivative, Potential), core (Trainer, TrainState, steps, losses),
                data (datasets, collate, padder, samplers, DataModule), neighbor.py (NeighborList),
                md (MD driver), compile.py (Compiler), deploy (engine-neutral contract),
                export (one module per format: aoti), hooks, ff_export, units.py, schema.py, frame.py
src/molrep/     embedding, interaction, equivariance (native operators), eq (ported cuEquivariance
                frontend), encoders/<arch>/ (encoder.py, layers.py, spec.py), heads
src/molpot/     potentials (one class per molrs style), heads, charge, forcefield, ir,
                derivation, composition
src/molzoo/     <network>/ (spec.py, potential.py, checkpoint.py, utils.py), specs/<network>.md
csrc/           native operator libraries: molix/ (neighbour, PME, scatter), equivariance/
interface/      C++ side: runtime/ (format loaders), lammps/ (pair_style molnex), tests/ (ctest)
tests/          unit tests, mirroring src/
benchmarks/     experiment code and reports
docs/           public documentation (built with zensical; config zensical.toml)
scripts/        env/activate.sh, test-mirror and affected-test checks, porting helpers
runs/, logs/    experiment outputs and job logs (not source)
```

## Environment

molnex runs in its own uv environment, one per architecture: `.venv-x86_64`
(login / CPU nodes) and `.venv-aarch64` (GH200). Use it through

```bash
source scripts/env/activate.sh      # sets PY and PYTHONPATH (molnex only)
"$PY" -m pytest tests/ -v
```

Create the environment (once per architecture; molpy is built from the git pin
in `pyproject.toml`, which needs a Rust toolchain):

```bash
uv venv --python 3.12 .venv-$(uname -m)
uv pip install --python .venv-$(uname -m)/bin/python "torch>=2.15"   # the CUDA build matching the node
uv pip install --python .venv-$(uname -m)/bin/python -r pyproject.toml --extra dev --extra bench
```

A worktree reuses the checkout's environment with `MOLNEX_VENV=<checkout>/.venv-$(uname -m)`.

molpy / molhub / mollog are installed non-editable and molrs is built in as a
release wheel, so edits to those trees reach molnex only on a rebuild. Never put
their working trees on `PYTHONPATH`. Python ≥ 3.12, `torch>=2.15`,
`tensordict>=0.14`; track the latest stable PyTorch.

On GH200 every environment or torch change requires rebuilding **all** native
libraries together against this interpreter's torch (`TORCH_CUDA_ARCH_LIST=9.0`):
molrs's `.so` and molnex's operator libraries (`csrc/` →
`build/csrc-aarch64/{molix,equivariance}/`, on `MOLNEX_OP_LIBRARY_PATH`). Runtime
`LD_LIBRARY_PATH` needs GCC 14 `lib64`, `torch/lib` and CUDA `lib64`.

## Tests

- `tests/` mirrors `src/`: `src/<pkg>/<area>/<module>.py` →
  `tests/test_<pkg>/test_<area>/test_<module>.py`; `FooClass` → `TestFooClass`.
  Gate: `python scripts/check_test_mirror.py --strict-spine`.
- `tests/` holds only `test_*.py`, `conftest.py`, `__init__.py` and data files.
  Shared test code lives in the nearest `conftest.py`.
- Unit tests only: one function or module each, seconds each. No end-to-end
  runs, reference-value regressions, benchmarks or profiling under `tests/`.
- Two tiers. The default run (`addopts = -m "not slow and not gpu"`) is CPU-only
  and finishes in minutes. `slow` marks anything that compiles, traces, exports,
  spawns DataLoader workers, overfits or rolls out MD; `gpu` marks anything that
  needs CUDA and runs only on a GPU node.
- Each behaviour is asserted once, at the lowest layer that owns it.
- Before a push: `python scripts/affected_tests.py --run`.

## CI

`.github/workflows/test.yml` runs every check of a change: pytest (fast tier on
a MolCrafts feature-branch push, 3.12 + 3.13 elsewhere), pre-commit hygiene +
ruff on every file, ty, the docs build and the workflow checks, on the shared
`MolCrafts/molcrafts-ci` actions. `test / result` is the one required check.

## Third-party surface

Under `src/`, `tests/` and `scripts/`: MolCrafts packages (`molpy`, `mollog`, …),
PyTorch / TensorDict, numpy, and the in-tree port of the cuEquivariance frontend
(`molrep.eq`, with its scipy / sympy / networkx / opt_einsum dependencies).

- Use `molpy` for Frame / Block / Box / Element / units; never import `molrs`.
- No `cuequivariance` / `cuequivariance_torch` imports (ruff bans them); every
  contraction is `molrep.equivariance`.
- No ASE, e3nn, mace-torch or other chemistry-ML wrappers.
- No `lammps` or `openmm` Python imports (ruff bans them). Anything that drives
  LAMMPS, including a subprocess `lmp`, lives under `interface/` only. OpenMM
  export is text-only.

## Design rules

- **No silent debt.** A bug, broken invariant or failing test found in code you
  touch or depend on is fixed now or reported with its location; never skipped,
  weakened or left unnamed.
- **Classes over free functions.** Domain concepts are types with methods;
  module-level functions only for pure math with no owner or thin re-exports.
  Every piece of a model is an `nn.Module` or a class with methods.
- **Primitive, single-responsibility public APIs.** No `make_*` / `build_*`
  factories around construction (alternate constructors only with distinct
  semantics, e.g. `from_file`), no all-in-one façades, no god structures.
- **Inline until the second real use.**
- **No global precision.** Every module takes `dtype` from its caller.
- **No probing reads on in-repo objects** (`getattr` with default, `hasattr`,
  `__getattr__`); only at an external-format boundary.
- **No branches in the hot loop.** Choices are made at construction.
- **Graph count** is `frame["graphs"].batch_size[0]`, never `index.max() + 1`.
- **No schema versions** in deployment metadata or manifests before 1.0.
- Prefer explicit `nn.Linear(in, out)` over `LazyLinear` on compile / export
  paths.

## Iron law: everything compiles, no graph breaks

Every hot path (encoders, potentials, energy / force / virial kernels,
neighbour-list update, integrators) runs under `torch.compile` with zero graph
breaks (`fullgraph=True`). Forbidden on a hot path: `.item()` / `int(tensor)`,
data-dependent shapes (boolean-mask indexing, `nonzero`, per-call `arange` of a
tensor-derived length), Python branches on tensor values, per-call `.to(device)`
of new CPU tensors, config reads, per-call dict keys. Dynamic sizes are fixed
capacity plus mask. Where a third-party op truly cannot compile, isolate it
behind the narrowest seam and name the break in the module docstring. Every new
hot-path module gets a compile test (explain → 0 breaks).

Static shapes are the MD default: the driver hands the derivative the list's
full capacity every step; dead pair rows are `(0, 0)` self-loops at
`molix.schema.dead_pair_shift(cutoff)`; ghost atoms are removed by multiplying
`atoms.mask` into per-atom energies; `Compiler(cuda_graphs=True)` is the MD
compiler. Training batches are capacity-first: the padder owns the static shape
(`MoleculePadder.from_counts(counts, atoms=2**k, cutoff=)`), pads the graph count
too, and the loader packs under `padder.budgets()`.

## No training before verified optimisation

No training run starts until the exact network, data path, batching and target
hardware are validated: dataset provenance, units and splits checked; packed and
reference execution agree on outputs, losses and gradients; every head overfits
a tiny set; real packed batches are profiled; batch sizes are calibrated on the
target accelerator; a bounded smoke run shows loss movement, validation,
checkpoint / resume. Only bounded validation, profiling and calibration jobs may
run before that. A clean or committed git tree is not a gate.

## Data contract

### Post-collate batch schema

Two shapes. A dataset sample (MolHub side, `FrameDataset[i]`) is a flat dict;
after `molix.data.collate.collate_molecules` the batch is a nested `TensorDict`:

```
TensorDict (batch_size=[])
├── atoms   (batch_size=[N])   Z, pos (Å), batch, mask?, mass?, vel?, molecule?
├── pairs   (batch_size=[E])   pair_index (E, 2), pair_diff (E, 3), pair_dist (E,), shifts?
├── graphs  (batch_size=[B])   num_atoms, cell? (B, 3, 3), targets
└── bonds   (batch_size=[])    bond_index (2, M), bond_types
```

Encoders write `atoms.node_features` / `pairs.edge_features` in place. molnex
defines no on-disk format; acquiring and storing data is MolHub's. A dataset
carries no neighbour graph: `molix.neighbor.NeighborList` builds it.

### Edge convention

```
pair_index[:, 0]  source atom (centre in Allegro, sender in MACE)
pair_index[:, 1]  target atom (neighbour / receiver)
pair_diff         pos[target] - pos[source]
pair_dist         ‖pair_diff‖
```

`pair_index` is `(E, 2)` everywhere, both orientations present by default
(`NeighborList(cutoff, pbc=False, half=False)`). Chemistry-layer code says
`pairs` / `pair_*`; inside `molrep` / `molzoo` blocks the same list is read as
graph edges (`edge_index`, `edge_diff`). The seam is the encoder's first line.

### pair_index vs bond_index

| field | shape | meaning |
|---|---|---|
| `pair_index` | `(E, 2)` | geometric neighbour graph within a cutoff, rebuilt from positions |
| `bond_index` | `(2, M)` | fixed covalent topology, with `bond_types` |

The shapes differ on purpose so one cannot be used as the other; bonded terms
reject an `(E, 2)` tensor.

### TensorDict Contract

The batch is a plain `TensorDict`. `molix.frame.TensorFrame` is a typed view of
it with no storage and no behaviour; `TensorFrame.from_tensordict(batch)` is
zero-copy. No batch container subclasses that own storage or methods, no
`@tensorclass` wrappers.

### Row counts

`frame["atoms"].n_rows` is a block's length; `Dataset.counted_tables` declares a
stored per-row vector; `Dataset.count_rows(table)` measures; every batch budget
asks through `BaseDataset.nrows_of(source, table)`.

## Training state

### State namespace contract

`TrainState` has fixed top-level keys (`epoch`, `global_step`, `stage`,
`steps_since_last_eval`, `best_metric`) and four namespace dicts: `train`,
`eval`, `performance`, `gpu`. Writes always nest
(`state["train"]["loss"] = …`); slash or tuple keys are rejected on write. Reads
accept `state["eval"]["MAE"]`, `state["eval/MAE"]` or `state[("eval", "MAE")]`.
Hooks write only to their phase's namespace and never share buffers between
train and eval. Eval-publishing hooks write from `on_eval_step_complete`.

### Steps and derivatives

- Every batch-level derivative is
  `molix.autograd.Derivative(energy, of="graphs.energy", wrt=…)`
  (`"atoms.pos"` → `atoms.forces`, `"graphs.strain"` → `graphs.virial`). A
  potential subclasses `molix.autograd.Potential`, implements `energy(frame)`,
  and builds `self._derivative = Derivative(self.energy, wrt=wrt)` last in
  `__init__`. There is no other force path.
- `DefaultTrainStep.forward_loss` is an eager prologue (marks the derivative's
  leaves) plus the traced body `_traced_forward_loss` that
  `Trainer.compile(step=True)` compiles.

## Networks (molzoo)

Every molzoo subpackage is one named network; encoders and their blocks live in
`molrep/encoders/<arch>/`, heads and terms in `molpot`. A network product
subclasses its encoder and `Potential`, takes a typed pydantic spec
(`extra="forbid"`), and has exactly two public methods: `energy(frame)` and
`forward`. Official weights load through `<Network>.load(path, …)` with a
`CheckpointRemap` key table. Import a network from its subpackage;
`molzoo/__init__.py` is a docstring.

Each network has an implementation contract at `src/molzoo/specs/<network>.md`,
mirrored byte-identically to `docs/molzoo/specs/<network>.md`. The spec's
equations and reference crosswalk are written from the paper and reference
implementation before the code.

Every physical model cites its publication in the module docstring, matches its
equations (deviations documented), is validated numerically against a
reference, and preserves the physical symmetries.

## Deployment

Three decoupled layers: contract → format → engine. `molix.deploy` owns the
engine-neutral `AtomEnergyModel` contract and `DeployMetadata`; `molix.export`
holds one module per format (`aoti`); `interface/runtime/` loads a format
without knowing the engine; `interface/lammps/` is the only LAMMPS-aware layer.
AOTI only.

## Classical force fields

One energy implementation per physical potential; fixed, trainable or
reference-plus-delta parameters are parameter sources, not subclasses. molpy's
ForceField IR owns parameter import, unit and form conversion and native
serialisation; molnex consumes canonical tables. Pair potentials weight pairs by
the field's `special_bonds` via `pairs.relation`. Units go through
`from molix.units import units`; never write a conversion factor as a float.

## Docstrings

Google style with tensor shapes, and the paper reference for any physical
model.

## History

Design notes and specs that lived under `.claude/` were removed on 2026-11-23.
Code comments that cite `.claude/notes/<file>` or `.claude/specs/<file>` refer
to them; read one with `git show 2965464:.claude/notes/<file>` (some specs had
been removed earlier and need `git log --all -- <path>`).
