# Installation

## Prerequisites

Before installing MolNex, ensure you have:

- Python >= 3.12
- PyTorch >= 2.14 (with CUDA support recommended for GPU training)
- `molcrafts-molpy` ≥ 0.20.0 for `Unit`, `UnitPreset` and `UnitRegistry`,
  built from a sibling `../molpy` checkout (needs the Rust toolchain molpy's
  `rust-toolchain.toml` names)
- `molcrafts-mollog` ≥ 1.3.0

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
git clone https://github.com/MolCrafts/molnex.git
cd molnex

# Install with dev dependencies
uv pip install -e ".[dev]"
```

To install documentation dependencies as well:

```bash
uv pip install -e ".[dev,docs]"
```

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
