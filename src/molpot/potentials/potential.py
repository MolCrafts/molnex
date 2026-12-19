"""The two shapes of a molrs style's differentiable torch implementation.

A molpot potential is the torch twin of one molrs force-field style
(``"bond:harmonic"``, ``"pair:lj/cut"``, …) and prices exactly what molrs
prices, in molrs's convention — LAMMPS's: no hidden ½, angle-valued parameters
in degrees, the improper dihedral of the atoms as stored. molrs is the
numerical oracle; molnex adds only the autograd.

Every style is a :class:`molix.autograd.Potential` — the protocol of one energy
term (operator, 2026-10-30): ``energy(frame)`` writes ``atoms.energy`` ``(N,)``
and ``graphs.energy`` ``(B,)``, ``forward`` is the
:class:`~molix.autograd.Derivative`. Each term's energy is split equally over its
atoms (LAMMPS ``compute pe/atom``), so a graph's atom energies sum to its energy.

Parameters come from one of three places, the first present wins:

* **passed in** — ``graph_energy(frame, k=..., r0=...)`` and the other per-term
  primitives, one row per term (bonded) or per atom (pair);
* **the frame's columns** — ``bonds.k``, ``bonds.r0``, ``atoms.epsilon``, … named
  by the style's parameters, one row per term or per atom. This is how a learned
  model hands over what its heads predicted, and what ``energy``
  reads;
* **carried** — the per-type table read from the force field's types at
  construction (:meth:`from_style`), looked up through the frame's integer
  ``<namespace>.type`` column (``atoms.type`` for pair styles), which indexes
  the style's types in declaration order.

Dead rows contribute zero by multiplication with their ``mask``, never by
selection, so shapes stay static under ``torch.compile``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, cast

import torch
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential
from molix.schema import ATOMIC_ENERGY_KEY, ENERGY_KEY
from molrep.embedding.geometry import edge_vectors

__all__ = ["BondedPotential", "PairPotential"]

#: molrs category → batch namespace. The batch speaks ``propers`` where molrs
#: speaks ``dihedrals``.
NAMESPACE: dict[str, str] = {
    "bond": "bonds",
    "angle": "angles",
    "dihedral": "propers",
    "improper": "impropers",
}

_INDEX_COLUMNS = ("atomi", "atomj", "atomk", "atoml")

#: Å. The distance an unbounded pair style (``cutoff = inf``) gives the rows it
#: does not price. At ``r = inf`` an exponential form's parameter gradient is
#: ``inf · 0 = NaN``; here every closed form is zero with a zero gradient in
#: float32, while ``r¹²`` stays finite.
UNBOUNDED_OUTSIDE = 1.0e3


def _graph_count(frame: TensorDictBase) -> int:
    """``B``, the graph slots of the batch (dead slots included)."""
    return int(frame["graphs"].batch_size[0])


def _write_energies(frame: TensorDictBase, energy: torch.Tensor) -> TensorDictBase:
    """Write per-atom ``energy`` ``(N,)`` (ghost atoms zeroed) and its graph sums ``(B,)``."""
    atoms = frame["atoms"]
    if "mask" in atoms.keys():
        energy = energy * atoms["mask"].to(energy.dtype)
    frame[ATOMIC_ENERGY_KEY] = energy
    batch = atoms["batch"].long()
    frame[ENERGY_KEY] = energy.new_zeros(_graph_count(frame)).index_add(0, batch, energy)
    return frame


class BondedPotential(Potential):
    """A style whose terms each read ``width`` atoms of one covalent namespace.

    Subclasses state ``style``, ``width`` and ``params`` (the molrs parameter
    names, in order) and implement :meth:`term_energy`.

    Args:
        table: Per-type parameters, name → ``(n_types, ...)``, or ``None`` when
            the parameters come from the call or the frame's columns.
        wrt: Variables :meth:`forward` differentiates.
    """

    style: ClassVar[str]
    width: ClassVar[int]
    params: ClassVar[tuple[str, ...]]

    def __init__(
        self, table: Mapping[str, torch.Tensor] | None = None, *, wrt: Sequence[str] = ()
    ) -> None:
        super().__init__()
        self.namespace = NAMESPACE[self.style.split(":", 1)[0]]
        self.has_table = table is not None
        if table is not None:
            missing = [name for name in self.params if name not in table]
            if missing:
                raise ValueError(f"{self.style}: table lacks {missing}")
            for name in self.params:
                self.register_buffer(f"table_{name}", torch.as_tensor(table[name]))
        self._derivative = Derivative(self.energy, wrt=wrt)

    @classmethod
    def from_style(cls, style: Any, **_: Any) -> BondedPotential:
        """The potential of one molpy style, carrying its types' parameters.

        Args:
            style: A molpy ``Style`` of this class's category and name.

        Returns:
            The potential, with a per-type table when the style declares types.
        """
        types = list(style.get_types())
        if not types:
            return cls()
        return cls(cls.table_from_types(types))

    @classmethod
    def table_from_types(cls, types: Sequence[Any]) -> dict[str, torch.Tensor]:
        """Stack the types' parameters into one ``(n_types,)`` row per name."""
        return {
            name: torch.tensor([float(t.params[name]) for t in types], dtype=torch.float64)
            for name in cls.params
        }

    def term_energy(self, x: torch.Tensor, **params: torch.Tensor) -> torch.Tensor:
        """Energy of each term from its gathered atoms.

        Args:
            x: ``(M, width, 3)`` Å, in the stored atom order.
            **params: One row per term, named by :attr:`params`.

        Returns:
            ``(M,)`` in the force field's energy unit.
        """
        raise NotImplementedError

    def index(self, frame: TensorDictBase) -> torch.Tensor:
        """``(width, M)`` atom indices of this style's namespace."""
        block = frame[self.namespace]
        if self.namespace == "bonds" and "bond_index" in block.keys():
            return block["bond_index"].long()
        return torch.stack([block[column].long() for column in _INDEX_COLUMNS[: self.width]])

    def values(
        self, frame: TensorDictBase, params: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """The per-term parameters: passed, else the frame's columns, else the table's rows."""
        if params:
            missing = [name for name in self.params if name not in params]
            if missing:
                raise KeyError(f"{self.style}: parameters {missing} were not passed")
            return {name: params[name] for name in self.params}
        block = frame[self.namespace]
        if all(name in block.keys() for name in self.params):
            return {name: block[name] for name in self.params}
        if not self.has_table:
            raise ValueError(
                f"{self.style}: no parameters were passed, {self.namespace} carries no "
                f"{list(self.params)} columns and the style declares no types"
            )
        # The collate spells a bond's type ``bond_types`` and every other term's ``type``.
        column = "bond_types" if self.namespace == "bonds" else "type"
        type_id = frame[self.namespace, column].long()
        return {name: self.get_buffer(f"table_{name}")[type_id] for name in self.params}

    def term_energies(
        self, frame: TensorDictBase, **params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(index (width, M), energy (M,))`` — each term's atoms and its energy, dead rows 0.

        Args:
            frame: Batch with ``atoms.pos`` and this style's namespace (``mask``
                and ``type`` optional).
            **params: Per-term parameters; omitted to use the carried table.
        """
        index = self.index(frame)
        pos = frame["atoms", "pos"]
        values = self.values(frame, params)
        # index_select, not pos[index.T]: its backward is an index_add, not the sort-based
        # indexing_backward kernel that serialises on atoms shared by many terms.
        x = pos.index_select(0, index.T.reshape(-1)).view(index.shape[1], index.shape[0], 3)
        energy = self.term_energy(x, **{k: v.to(pos.dtype) for k, v in values.items()})
        block = frame[self.namespace]
        if "mask" in block.keys():
            energy = energy * block["mask"].to(energy.dtype)
        return index, energy

    def graph_energy(self, frame: TensorDictBase, **params: torch.Tensor) -> torch.Tensor:
        """Energy per graph ``(B,)``, nothing written.

        Args:
            frame: Batch with ``atoms.pos``, ``atoms.batch``, ``graphs`` and this
                style's namespace (``mask`` and ``type`` optional).
            **params: Per-term parameters; omitted to read the frame's columns
                or the carried table.
        """
        index, energy = self.term_energies(frame, **params)
        graph = frame["atoms", "batch"].long()[index[0]]
        return energy.new_zeros(_graph_count(frame)).index_add(0, graph, energy)

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` and ``graphs.energy`` ``(B,)``.

        Parameters from the frame's columns, else the carried table; ghost atoms
        (``atoms.mask``) carry 0.
        """
        return _write_energies(frame, self.atom_energy(frame))

    def atom_energy(self, frame: TensorDictBase, **params: torch.Tensor) -> torch.Tensor:
        """Energy per atom ``(N,)``: each term's energy split equally over its atoms.

        LAMMPS ``compute pe/atom``'s convention (a bond ½ to each end, an angle
        ⅓, a dihedral ¼), so the atom energies of a graph sum to its energy.
        """
        index, energy = self.term_energies(frame, **params)
        share = (energy / index.shape[0]).repeat(index.shape[0])
        n_atoms = frame["atoms", "pos"].shape[0]
        return energy.new_zeros(n_atoms).index_add(0, index.reshape(-1), share)


class PairPotential(Potential):
    """A style priced over the cutoff pair list.

    Reads ``pairs.pair_index`` ``(E, 2)``, the lattice remainder (``shifts``,
    else ``pair_diff``) and ``relation`` (``0`` none, ``1``/``2``/``3`` =
    1-2/1-3/1-4). A pair at relation ``c`` is weighted by the force field's
    ``special_bonds`` entry for that class. Only the ``source < target``
    orientation is live (a periodic self-image ``(i, i, s ≠ 0)`` is dropped by
    that rule, and so are the padding self-loops); each live pair's energy is
    split half and half over its atoms.

    Args:
        cutoff: Radius beyond which a pair contributes nothing, Å.
        special: ``(w12, w13, w14)`` — this style's ``special_bonds`` weights.
        wrt: Variables :meth:`forward` differentiates.
    """

    style: ClassVar[str]
    special: torch.Tensor

    def __init__(
        self,
        *,
        cutoff: float,
        special: Sequence[float],
        wrt: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if cutoff <= 0:
            raise ValueError(f"{self.style}: cutoff must be positive, got {cutoff}")
        if len(special) != 3:
            raise ValueError(f"{self.style}: special must be (w12, w13, w14), got {special}")
        self.cutoff = float(cutoff)
        self.outside = self.cutoff if math.isfinite(self.cutoff) else UNBOUNDED_OUTSIDE
        self.register_buffer(
            "special",
            torch.tensor([1.0, *(float(w) for w in special)], dtype=torch.float64),
            persistent=False,
        )
        # Built over the bound method, so a subclass's later attributes are read at call time.
        self._derivative = Derivative(self.energy, wrt=wrt)

    @classmethod
    def special_bonds(cls, forcefield: Any) -> tuple[Sequence[float], Sequence[float]]:
        """The force field's ``(lj, coul)`` special-bond triples, each ``(w12, w13, w14)``.

        Raises:
            ValueError: The force field declares no ``special_bonds``; a pair
                style cannot be priced without them (molpy leaves them unset
                rather than assuming a default).
        """
        declared = forcefield.special_bonds
        if declared is None:
            raise ValueError(
                f"{cls.style}: the force field declares no special_bonds "
                "(ForceField.set_special_bonds)"
            )
        return declared

    def geometry(self, frame: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(pair_index, r, weight)`` at the live positions.

        ``weight`` is the special-bonds weight on live in-range rows and ``0``
        elsewhere; ``r`` is replaced on rows outside the range (by the cutoff,
        or :data:`UNBOUNDED_OUTSIDE` for an unbounded style) so no ``1/r`` there
        is singular and no parameter gradient there is ``NaN``.
        """
        pair_index, _, r, weight = self._geometry_with_vectors(frame)
        return pair_index, r, weight

    def _geometry_with_vectors(
        self, frame: TensorDictBase
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keep the same imaged displacements for radial and angular interactions."""
        pos = cast(torch.Tensor, frame["atoms", "pos"])
        pairs = cast(TensorDictBase, frame["pairs"])
        pair_index = cast(torch.Tensor, pairs["pair_index"]).long()
        src, tgt = pair_index[:, 0], pair_index[:, 1]
        if "shifts" in pairs.keys():
            vectors = edge_vectors(pos, pair_index) + pairs["shifts"].to(pos.dtype)
        elif "pair_diff" in pairs.keys():
            vectors = edge_vectors(pos, pair_index, edge_diff=pairs["pair_diff"].to(pos.dtype))
        else:
            vectors = edge_vectors(pos, pair_index)
        r = (vectors * vectors).sum(-1).clamp_min(1e-24).sqrt()
        live = src < tgt
        inside = live & (r < self.cutoff)
        # Required, not defaulted: without it every bonded pair would be priced
        # at full strength, a different force field computed in silence.
        relation = cast(torch.Tensor, pairs["relation"]).long()
        weight = self.special.to(pos.dtype)[relation] * inside.to(pos.dtype)
        r = torch.where(inside, r, r.new_full((), self.outside))
        return pair_index, vectors, r, weight

    def pair_energy(
        self, frame: TensorDictBase, **params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(pair_index (E, 2), energy (E,))`` — each row's energy, 0 on rows not priced."""
        raise NotImplementedError

    def graph_energy(self, frame: TensorDictBase, **params: torch.Tensor) -> torch.Tensor:
        """Energy per graph ``(B,)``, nothing written: :meth:`pair_energy` by the source's graph."""
        pair_index, per_pair = self.pair_energy(frame, **params)
        graph = frame["atoms", "batch"].long()[pair_index[:, 0]]
        return per_pair.new_zeros(_graph_count(frame)).index_add(0, graph, per_pair)

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write ``atoms.energy`` ``(N,)`` and ``graphs.energy`` ``(B,)``.

        Parameters from the frame's columns, else the carried table; ghost atoms
        (``atoms.mask``) carry 0.
        """
        return _write_energies(frame, self.atom_energy(frame))

    def atom_energy(self, frame: TensorDictBase, **params: torch.Tensor) -> torch.Tensor:
        """Per-atom energy ``(N,)``: each live pair's energy split half and half."""
        pair_index, per_pair = self.pair_energy(frame, **params)
        half = 0.5 * per_pair
        n_atoms = frame["atoms", "pos"].shape[0]
        return (
            per_pair.new_zeros(n_atoms)
            .index_add(0, pair_index[:, 0], half)
            .index_add(0, pair_index[:, 1], half)
        )
