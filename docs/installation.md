# Installation

## Prerequisites

Before installing MolNex, ensure you have:

- Python >= 3.12
- PyTorch >= 2.14 (with CUDA support recommended for GPU training)
- The local MolPy 0.20.1 checkout with `molpy.protocols` for shared frames and force fields
- `molcrafts-mollog` ≥ 1.3.0

Check your versions:

```bash
python3 --version
python3 -c "import torch; print(torch.__version__)"
```

## Installing MolNex

With the local `molpy` and `molnex` checkouts alongside one another, run
these commands from `molnex`. The development lockfile uses the same
`../molpy/molpy` source.

```bash
uv pip install -e ../molpy/molpy -e ".[dev]"
python -c "import molpy as mp; from molpy.protocols import FrameLike; assert isinstance(mp.Frame(), FrameLike); print(mp.__version__, mp.__file__)"
```

Use that environment's Python for the [static force-field workflow](molpot/user-guide/forcefield-system.md).
The shared protocols and the complete deck writer ship in the local MolPy
source. Rebuild its Python extension after changing its Rust code. A runner
with the same sibling checkout uses it directly. For a hosted runner, set
the repository variable `MOLPY_REF` to the corresponding published Git commit.

To install documentation dependencies as well:

```bash
uv pip install -e ../molpy/molpy -e ".[dev,docs]"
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
