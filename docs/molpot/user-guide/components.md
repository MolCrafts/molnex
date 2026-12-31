# Components

MolPot provides potential terms, the collection that sums them, pooling
layers, and derivation operators.

For the learnable Class-I path (`OPLSAAForceField` **is** a
`molpy.ForceField`, `to_potentials()` is the torch override), use
[ForceField](forcefield.md) and the
[Class-I tutorial](../tutorials/class-i-forcefield.md).

## Potential Terms

A style potential is a `molix.autograd.Potential`. `energy(frame)` writes
`atoms.energy` and `graphs.energy` from the frame's columns, or from the type
table the style carried at construction. `forward` is the derivative named by
`wrt`.

```python
from molpot.potentials import AngleHarmonic, BondHarmonic, LJCut

lj = LJCut(cutoff=10.0, special=(0.0, 0.0, 0.5))
bond = BondHarmonic()
angle = AngleHarmonic()
```

`LJCut` reads one `epsilon` (well depth) and one `sigma` (Å) per atom —
`atoms.epsilon` / `atoms.sigma`, or the style's type table — and mixes them
into one pair. The rule is part of the style's identity: the same table
combined two ways is two force fields on every cross pair. Pass it as
`mixing`:

- `"arithmetic"` — `sigma` arithmetic, `epsilon` geometric
  (`MixingRule.LORENTZ_BERTHELOT`). The AMBER / CHARMM rule, and molrs's
  default.
- `"geometric"` — both geometric (`MixingRule.GEOMETRIC`). The OPLS-AA rule.

```python
from molpot.potentials import LJCut

lj_opls = LJCut(cutoff=10.0, special=(0.0, 0.0, 0.5), mixing="geometric")
```

Only the `source < target` orientation is live. A pair at relation `c`
(`pairs.relation`: `0` none, `1`/`2`/`3` = 1-2/1-3/1-4) is weighted by this
style's `special_bonds` entry. On the Class-I path you declare the rule on
the style, `def_pairstyle("lj/cut", mixing="geometric")`, and it is recorded
in the model manifest. MolPy I/O reads the mixing convention of a native force
field. See [Typed systems and MolPy I/O](forcefield-system.md).

## Pooling

Pooling layers reshape encoder output before a head reads it.

```python
from molpot.pooling import LayerPooling, SumPooling

layer_pool = LayerPooling("mean")
sum_pool = SumPooling()
```

## The collection

`Potentials` is itself a `molix.autograd.Potential`. `energy(frame)` runs
each member and writes the summed `atoms.energy` / `graphs.energy`, plus one
`graphs.energy_<key>` per member (`:` and `/` in a style key spelled `_`).
`forward` is the derivative of that sum. `from_forcefield(ff)` builds one
member per non-atom style.

```python
from molpot.potentials import LJCut, Potentials

lj = LJCut(cutoff=10.0, special=(0.0, 0.0, 0.5))
pots = Potentials({"lj": lj}, wrt=("atoms.pos",))
frame = pots(frame)
```

`energy` reads whatever each member reads — for `LJCut`, `atoms.epsilon`,
`atoms.sigma`, `pairs.pair_index`, `pairs.relation`, and the imaged
`pairs.pair_diff` when present — and `forward` adds the `wrt` derivatives:
`atoms.forces` for `"atoms.pos"`, `graphs.virial` for `"graphs.strain"` on a
one-graph periodic batch. `wrt=()` makes the collection the energy alone. See
[Gradients](gradients.md).
