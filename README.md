# MolNex

[![CI](https://img.shields.io/github/actions/workflow/status/MolCrafts/molnex/test.yml?label=CI)](https://github.com/MolCrafts/molnex/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

## Vision

How much of a gain in force accuracy comes from the molecular representation?
MolNex aims to make that question testable by letting researchers change a
model while keeping the data, training procedure and evaluation fixed.

## Example

This [training example](docs/molzoo/tutorials/index.md) assumes two prepared
datasets, `train_ds` and `val_ds`, with reference energies and forces. The
data module builds a neighbour list for each batch. The model predicts
energies and differentiates them with respect to position to obtain forces.

```python
import torch
import torch.nn.functional as F
from molix.core.trainer import Trainer
from molix.data import DataModule
from molix.neighbor import NeighborList
from molzoo.allegro import AllegroPotential, AllegroSpec

dm = DataModule(
    train_ds, val_ds, batch_tasks=[NeighborList(cutoff=5.0)], batch_size=32
)

model = AllegroPotential(
    AllegroSpec(atomic_numbers=[1, 6, 7, 8], r_max=5.0, l_max=2, num_layers=2),
    wrt=("atoms.pos",),
    dtype=torch.float64,
)


def loss_fn(pred, batch):
    energy = F.mse_loss(pred["graphs", "energy"], batch["graphs", "energy_ref"].double())
    forces = F.mse_loss(pred["atoms", "forces"], batch["atoms", "forces_ref"])
    return energy + 10.0 * forces


trainer = Trainer(
    model=model,
    loss_fn=loss_fn,
    optimizer_factory=lambda params: torch.optim.Adam(params, lr=1e-3),
)
trainer.train(dm, max_epochs=100)
```

Once exported, the model can run as a pair style with each atom type
mapped to an atomic number.

```text
plugin load molnexplugin.so
pair_style molnex model_dir
pair_coeff * * 1 6 7 8
```

## How models share a training loop

A batch gives atoms, pairs and graphs distinct namespaces. A representation
can change internally while the trainer and loss still read the same named
quantities. In the example, differentiating energy with respect to atomic
positions supplies the forces for the second loss term.

The packages follow this division of work. `molix` handles data, training and
deployment. `molrep` supplies representations, `molpot` composes potentials
and `molzoo` assembles reference models.

[General FF](benchmarks/general_ff/README.md) uses MolPy to prepare fixed
molecular graphs and MolNex to fit or generate static force-field tables.
See the [architecture review](benchmarks/general_ff/ARCHITECTURE.md) and
[engineering benchmarks](benchmarks/general_ff/engineering/README.md).
Frozen weights are supplied separately.

MolNex is under active development and has no tagged release. Public
interfaces may change between minor versions.

## Building MolNex

MolNex is installed from a source checkout. Requirements:

- Python 3.12 or later
- PyTorch 2.14 or later and TensorDict 0.14 or later
- a C++20 compiler, CMake 4.0 or later and Ninja, for the native operator
  library that the build compiles against the installed PyTorch
- [molpy](https://github.com/MolCrafts/molpy) (`molcrafts-molpy` ≥ 0.20.0),
  which provides the `Frame`, the force-field model and the unit registry. It
  is built from a sibling checkout at `../molpy`, at the commit
  [`.github/ci.toml`](.github/ci.toml) pins, which needs the Rust
  toolchain that molpy's `rust-toolchain.toml` names
- [mollog](https://github.com/MolCrafts/mollog) (`molcrafts-mollog` ≥ 1.3),
  installed from PyPI as a dependency
- the CUDA toolkit for the CUDA kernels (optional)

```bash
git clone https://github.com/MolCrafts/molnex.git
cd molnex
uvx --from "molcrafts-ci @ git+https://github.com/MolCrafts/molcrafts-ci@v1" molci partners  # ../molpy
uv pip install -e ".[dev]"
pytest tests/
```

The default `pytest` run is the CPU unit tier. Tests that compile, export or
roll out a model are marked `slow` and tests that need a CUDA device are
marked `gpu`; they run with `pytest -m slow` and `pytest -m gpu`. The CUDA
operator libraries are built from [`csrc`](csrc) with
`-DMOLNEX_OP_ENABLE_CUDA=ON` and located at run time through
`MOLNEX_OP_LIBRARY_PATH`. The LAMMPS plugin is built separately against a
LAMMPS source build, as described in the
[plugin guide](interface/lammps/README.md). The
[installation page](docs/installation.md) covers the Python side.

## Documentation

- [The manual](https://docs.molcrafts.org/molnex/) is built from
  [`docs`](docs/index.md) with Zensical.
- [Molix](docs/molix/index.md): the trainer, hooks, data modules, molecular
  dynamics, units, force-field export and profiling
- [MolRep](docs/molrep/index.md): encoders and embeddings
- [MolPot](docs/molpot/index.md): potential components, the Class-I force
  field, gradients and forces
- [MolZoo](docs/molzoo/index.md): the model tutorial, the Allegro and MACE
  guides, and the model specifications
- [API reference](docs/api/index.md), generated from the source
- [`pair_style molnex`](interface/lammps/README.md): the calling convention,
  the two modes, units and the plugin build
- [Issue tracker](https://github.com/MolCrafts/molnex/issues)

## Directory organization

- [`src/molix`](src/molix): Training, data pipeline, molecular dynamics,
  compilation, export and the command line
- [`src/molrep`](src/molrep): Embeddings, encoders and equivariant operations
- [`src/molpot`](src/molpot): Potential terms, force fields, heads and
  composition
- [`src/molzoo`](src/molzoo): Named models and their specifications
- [`csrc`](csrc): Native operator libraries, `molix` and `equivariance`
- [`interface`](interface): The C++ runtime, the LAMMPS plugin and their
  tests
- [`tests`](tests): Unit tests, mirroring `src`
- [`benchmarks`](benchmarks): Timing and verification scripts and their batch
  job files
- [`regressions`](regressions): Reference-comparison scripts
- [`docs`](docs): Sources of the manual

## Contributing

Changes are submitted as pull requests against the `dev` branch of
<https://github.com/MolCrafts/molnex>. The checks are
listed in `.github/ci.toml`. Install the hooks, which run the quick ones, once
per clone; `master` runs all of them:

```bash
uv tool install "molcrafts-ci @ git+https://github.com/MolCrafts/molcrafts-ci@v1"
uvx pre-commit install
```

The checks use the `.venv` as it is. `.github/ci-setup.sh` makes the one that CI
uses, with CPU PyTorch.

## License

MolNex is distributed under the [BSD 3-Clause License](LICENSE).

## Capabilities

- Model families (`molzoo`)
  - MACE: `MaceMatpes`, `MaceOmol`, `MaceOff`, `MaceLes` with latent Ewald
    summation, and the polarizable `MacePolar`; official checkpoints are read
    by `load`
  - Allegro: `AllegroPotential`; official `.nequip.zip` packages are read by
    `load`
  - PiNet2: `PiNetPotential`, `PiNetDipole`, `PiNetPolarizability`
  - Learnable Class-I force fields: `Rondo`, and `ByteFF` with a loader for
    ByteFF-26 members
  - A specification per model under `src/molzoo/specs`, mapping the paper to
    the code
- Representations (`molrep`)
  - Encoders: MACE, Allegro, PiNet2, MACE on a reference conformer,
    covalent-graph transformer, message passing over covalent bonds
  - Radial bases: Bessel, sinc-Bessel, polynomial, Gaussian
  - Cutoff functions: cosine, half-cosine, polynomial, tanh
  - Angular basis: spherical harmonics
  - Equivariant operations: channel-wise tensor product, symmetric
    contraction, Allegro contracter, weighted channels, equivariant linear
    layer, with CUDA kernels and a PyTorch reference implementation
- Potentials (`molpot`)
  - Bonded styles: `bond:harmonic`, `angle:harmonic`, `dihedral:periodic`,
    `dihedral:opls`, `improper:cvff`, `improper:periodic`
  - Pair styles: `pair:lj/cut`, `pair:coul/cut`
  - Other pair terms: ZBL repulsion, exponential repulsion, damped C6
    dispersion, charge transfer, induced-dipole polarization
  - Electrostatics: Ewald, PME, P3M, multipole Ewald, latent Ewald summation,
    Hartree energy of Gaussian-type densities
  - Charge models: electronegativity equalization, Fukui equilibration
  - Force fields: `ClassIForceField`, `OPLSAAForceField`; force constants from
    a Hessian by Seminario's method
  - Heads: energy, per-species scale and shift, dipole, permanent multipoles,
    hardness, polarizability, bond charges
  - Composition: `PotentialComposer`; `Sonata`, permanent multipole
    electrostatics on an Allegro-style encoder
  - Derivatives: forces and virial through `molix.autograd.Derivative`;
    Hessians through `HessianDerivation`
- Training (`molix`)
  - `Trainer` with a step protocol: default, multi-task, joint multi-source
    and distillation steps
  - Hooks: checkpointing, early stopping, gradient clipping, linear warm-up,
    metrics, TensorBoard, progress, journal, GPU memory and utilization,
    profiler
  - Losses: energy, force, charge, projected and partial Hessian, torsion
    profile, Boltzmann-weighted profile
  - Metrics: MAE, RMSE, MSE, R², accuracy
  - Data: datasets of molpy frames, collation into `atoms`, `pairs`, `graphs`
    and `bonds` namespaces, padding to static capacities, token-budget batch
    samplers, dataset mixtures, atomic energy dressing
  - Execution: `torch.compile` and CUDA graphs through `Compiler`
  - Fake quantization: FP16, BF16, INT8 and INT4 schemes
- Molecular dynamics (`molix.md`)
  - Integrators: velocity Verlet, Langevin
  - Barostat: Berendsen
  - Cutoff neighbor lists with periodic boundaries
  - Hooks: Maxwell–Boltzmann velocity initialization, trajectory output,
    checkpointing, energy-drift monitoring
- Deployment
  - AOT Inductor packages (`.pt2`) with a metadata file, written through
    `molix.deploy` and `molix.export.aoti`
  - `molnex_runtime`: a C++ loader that depends on LibTorch only
  - LAMMPS: `pair_style molnex`, in `fold` and `ghost` modes, for `real` and
    `metal` units, with per-atom energies
  - Classical force fields: LAMMPS data and settings files through
    `LammpsWriter`; OpenMM force records through `OpenMMAdapter`
- Native operators (`csrc`)
  - Neighbor pairs, PME and scatter, on CPU and CUDA
  - Equivariant contractions, on CUDA
- Command line
  - `molnex check`: environment self-check
  - `molnex profile`: Nsight Systems and Nsight Compute wrappers and report
    summaries

MolNex defines no dataset file format. A dataset reaches it as an indexable
collection of molpy frames; downloading, parsing and caching are left to
[molhub](https://github.com/MolCrafts/molhub).
