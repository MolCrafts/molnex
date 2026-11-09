# Build a Potential

This tutorial prices a Lennard-Jones pair list, then sums that term through
`Potentials`.

## 1. Call a pair style

`LJCut` is `pair lj/cut`: `4 εᵢⱼ [(σᵢⱼ/r)¹² − (σᵢⱼ/r)⁶]` inside the cutoff,
weighted by the pair's `special_bonds` entry. `energy(frame)` writes
`atoms.energy` `(N,)` and `graphs.energy` `(B,)`. Parameters come from the
frame's per-atom columns.

```python
import torch
from tensordict import TensorDict

from molpot.potentials import LJCut

lj = LJCut(cutoff=8.0, special=(0.0, 0.0, 0.5))

n = 4
pos = torch.tensor(
    [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [0.0, 3.5, 0.0], [3.5, 3.5, 0.0]],
    dtype=torch.float64,
)
# One row per neighbour, source < target. relation 0 is an unbonded pair.
pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
frame = TensorDict(
    {
        "atoms": TensorDict(
            {
                "pos": pos,
                "epsilon": torch.full((n,), 0.1, dtype=torch.float64),
                "sigma": torch.full((n,), 3.0, dtype=torch.float64),
                "batch": torch.zeros(n, dtype=torch.long),
            },
            batch_size=[n],
        ),
        "pairs": TensorDict(
            {
                "pair_index": pairs,
                "relation": torch.zeros(pairs.shape[0], dtype=torch.long),
            },
            batch_size=[pairs.shape[0]],
        ),
        "graphs": TensorDict({}, batch_size=[1]),
    },
    batch_size=[],
)

frame = lj.energy(frame)
print(frame["graphs", "energy"].shape)  # (1,)
```

`special=(w12, w13, w14)` is indexed by `pairs.relation`. Relation `0` is
always weight 1.

## 2. Sum terms

`Potentials` holds any potentials and owns the sum. Each member still writes
its own `graphs.energy_<key>`; the collection replaces `atoms.energy` and
`graphs.energy` with the totals. `forward` adds the derivatives `wrt` names.

```python
from molpot.potentials import Potentials

pots = Potentials({"lj": lj}, wrt=("atoms.pos",))
frame = pots(frame)
print(frame["graphs", "energy"].shape)     # (1,)
print(frame["graphs", "energy_lj"].shape)  # (1,), one column per member
print(frame["atoms", "forces"].shape)      # (4, 3)
```

`Potentials.from_forcefield(ff)` builds the same collection from a molpy
force field, one member per non-atom style.

## Next Steps

- [Components](../user-guide/components.md)
- [Gradients and Forces](../user-guide/gradients.md)
- [Potential Composition](../explanation/potential-composition.md)
