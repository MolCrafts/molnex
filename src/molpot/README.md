# molpot

ML potential toolkit: classical potential terms, the `Potentials` collection,
prediction heads and derivation operators.

## Modules

- `potentials/`: one `molix.autograd.Potential` per molrs style (BondHarmonic,
  AngleHarmonic, DihedralPeriodic, LJCut, PairCoulCut, …) and `Potentials`, the
  collection that sums any potentials — classical terms and MLIPs alike
- `heads/`: AtomicEnergyMLP, EnergyHead, TypeHead
- `derivation/`: EnergyAggregation, HessianDerivation (`H = d²E/dpos²`); batch-level `F` / `W` are `molix.autograd.Derivative`
- `pooling/`: LayerPooling, EdgeToNodePooling, SumPooling, MeanPooling, MaxPooling
- `composition/`: Sonata

## Usage

Every term is a `molix.autograd.Potential`: `energy(frame)` writes
`atoms.energy` and `graphs.energy` on a post-collate batch, and `forward` is
`Derivative(self.energy, wrt)` built once in `__init__`. A classical term reads
its parameters from the frame's columns.

```python
import torch
from tensordict import TensorDict

from molpot.potentials import BondHarmonic, LJCut, Potentials

# A four-atom chain: bonds 0-1, 1-2, 2-3; the full pair list with its
# topological relation (0 none, 1/2/3 = 1-2/1-3/1-4).
pairs = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 2, 2), (1, 3, 2), (0, 3, 3)]
pairs = pairs + [(j, i, c) for i, j, c in pairs]
frame = TensorDict(
    atoms=TensorDict(
        pos=torch.tensor(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.4, 0.0], [3.5, 1.5, 0.3]],
            dtype=torch.float64,
        ),
        batch=torch.zeros(4, dtype=torch.long),
        epsilon=torch.full((4,), 0.1, dtype=torch.float64),  # kcal/mol
        sigma=torch.full((4,), 3.0, dtype=torch.float64),  # Å
        batch_size=[4],
    ),
    bonds=TensorDict(
        atomi=torch.tensor([0, 1, 2]),
        atomj=torch.tensor([1, 2, 3]),
        k=torch.full((3,), 300.0, dtype=torch.float64),  # kcal/mol/Å², LAMMPS K
        r0=torch.full((3,), 1.5, dtype=torch.float64),  # Å
        batch_size=[3],
    ),
    pairs=TensorDict(
        pair_index=torch.tensor([[i, j] for i, j, _ in pairs]),
        relation=torch.tensor([c for _, _, c in pairs], dtype=torch.int8),
        batch_size=[len(pairs)],
    ),
    graphs=TensorDict(batch_size=[1]),
    batch_size=[],
)

bond = BondHarmonic()
frame = bond.energy(frame)  # atoms.energy (4,), graphs.energy (1,)

pots = Potentials(
    {"bond": BondHarmonic(), "lj": LJCut(cutoff=10.0, special=(0.0, 0.0, 0.5))},
    wrt=("atoms.pos",),
)
frame = pots(frame)
print(frame["graphs", "energy"].shape)  # (1,), the sum
print(frame["graphs", "energy_lj"].shape)  # (1,), one column per member
print(frame["atoms", "energy"].shape)  # (4,), sums to graphs.energy
print(frame["atoms", "forces"].shape)  # (4, 3)
```

`pots.energy(frame)` is the same sum without the derivative;
`wrt=("atoms.pos", "graphs.strain")` adds `graphs.virial` on a one-graph
periodic batch.

## Training Integration

Use `molix.Trainer` for training and `molix.core.losses` for loss functions.
