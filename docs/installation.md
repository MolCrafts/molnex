# Installation

## Prerequisites

Before installing MolNex, ensure you have:

- Python >= 3.12
- PyTorch >= 2.14 (with CUDA support recommended for GPU training)
- Git, a C++ compiler and rustup. molpy is built from a sibling `../molpy`
  checkout at `MOLPY_REF` in `.github/partners.env`, with the Rust toolchain
  its `rust-toolchain.toml` names.
- `molcrafts-mollog` ≥ 1.3.1

Check your versions:

```bash
python3 --version
python3 -c "import torch; print(torch.__version__)"
```

## Installing MolNex

MolNex takes molpy from a checkout next to its own, at the commit
`.github/partners.env` pins as `MOLPY_REF`; `pyproject.toml` points uv at
`../molpy/molpy`. Clone both side by side and install in editable mode:

```bash
git clone https://github.com/MolCrafts/molpy.git
git -C molpy checkout <MOLPY_REF>
git clone --branch dev https://github.com/MolCrafts/molnex.git
cd molnex

# Install with dev dependencies
uv pip install -e ".[dev]"
```

To install documentation dependencies as well:

```bash
uv pip install -e ".[dev,docs]"
```

## General FF

The offline parameterizer is available as `molnex-ff`. Check the installation
with `molnex-ff --help`. Building a parameter table requires a separate frozen
model kit. Pass its root with `--kit` or set `MOLNEX_FF_KIT`. The source
checkout contains the code and validation reports. Model weights and raw
training corpora are distributed separately.

For the optional research tests, install `.[dev,bench]` and run
`pytest -q interface/tests/general_ff` from the repository root.
The [General FF guide](https://github.com/MolCrafts/molnex/blob/dev/benchmarks/general_ff/README.md)
lists the data requirements for reproducing individual experiments.

## Verification

Check that all components are importable:

```python
import molix
import molrep
import molpot
import molzoo.mace

print("MolNex ecosystem installed successfully.")
```

## Next Steps

- [Molix Quick Start](molix/tutorials/quick-start.md)
- [Train a Graph Model](molix/tutorials/train-a-graph-model.md)
