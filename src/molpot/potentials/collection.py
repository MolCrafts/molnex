"""``Potentials`` — the collection of ``Potential``s, itself a ``Potential``.

A :class:`molix.autograd.Potential` is the protocol of one energy term — an
MLIP (MACE, Allegro, PiNet2) or a classical style (a bond style, LJ, Coulomb,
…). ``Potentials`` holds any number of them, keyed by name, and owns the sum:
its :meth:`~Potentials.energy` runs each member's ``energy`` and accumulates
``atoms.energy`` and ``graphs.energy`` (operator, 2026-10-30: there is no other
composer). It is the torch twin of molpy's ``Potentials``, the composite of
molpy's one ``Potential`` concept.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
from molpy.ff.forcefield import Style
from molpy.protocols import ForceFieldLike, borrow_forcefield
from tensordict import TensorDictBase

from molix.autograd import Derivative, Potential
from molix.schema import ATOMIC_ENERGY_KEY, ENERGY_KEY
from molpot.potentials.registry import registered, resolve

__all__ = ["Potentials"]


class Potentials(Potential, nn.ModuleDict):
    """A collection of potentials whose energy is the sum of theirs.

    Members are any potentials — classical style terms keyed by style
    (``"bond:harmonic"``, ``"pair:lj/cut"``, …), an MLIP, or both in one
    collection. :meth:`energy` writes the summed ``atoms.energy`` and
    ``graphs.energy`` and each member's graph energy as
    ``graphs.energy_<key>`` (``:`` and ``/`` of a style key spelled ``_``);
    :meth:`forward` is the :class:`~molix.autograd.Derivative` of that sum. A
    force field's styles become one collection through :meth:`from_forcefield`.

    Args:
        members: Name → potential, in summation order.
        wrt: Variables :meth:`forward` differentiates.

    Example::

        pots = Potentials.from_forcefield(ff)                 # one member per style
        frame = pots.energy(frame)                            # atoms / graphs energy
        both = Potentials({"mace": mace, **pots}, wrt=("atoms.pos",))
        frame = both(frame)                                   # + atoms.forces
    """

    def __init__(
        self, members: Mapping[str, nn.Module] | None = None, *, wrt: Sequence[str] = ()
    ) -> None:
        super().__init__(members)
        # Past ``nn.Module.__setattr__``: registered, the op would be a member of
        # the dict and priced. It holds no parameters or buffers.
        object.__setattr__(self, "_derivative", Derivative(self.energy, wrt=wrt))

    def energy(self, frame: TensorDictBase) -> TensorDictBase:
        """Write the members' summed ``atoms.energy`` / ``graphs.energy`` and each one's share.

        Each member writes both columns in turn; the sums replace them at the end.

        Raises:
            ValueError: The collection is empty.
        """
        if not len(self):
            raise ValueError("an empty Potentials prices nothing")
        atoms: torch.Tensor | None = None
        graphs: torch.Tensor | None = None
        for key, member in self.items():
            member.energy(frame)
            atom, graph = frame[ATOMIC_ENERGY_KEY], frame[ENERGY_KEY]
            frame["graphs", "energy_" + key.replace(":", "_").replace("/", "_")] = graph
            atoms = atom if atoms is None else atoms + atom
            graphs = graph if graphs is None else graphs + graph
        frame[ATOMIC_ENERGY_KEY] = atoms
        frame[ENERGY_KEY] = graphs
        return frame

    @classmethod
    def from_forcefield(cls, forcefield: ForceFieldLike) -> "Potentials":
        """One ``Potentials`` for a molpy ``ForceField``.

        The return value is that one object. Each non-atom style is a member
        of it, built by that style's ``from_style``; a style that declares
        types carries their parameters, and the others take theirs per call.
        ``atom`` styles price nothing and are skipped.

        Args:
            forcefield: A molpy ``ForceField`` — the force-field IR, owned by
                molrs; there is no second description of a force field here.

        Returns:
            The one collection, keyed ``"category:name"`` in declaration order.

        Raises:
            ValueError: A declared style has no registered potential.
        """
        native = borrow_forcefield(forcefield)
        members: dict[str, nn.Module] = {}
        for style in native.get_styles(Style):
            if style.category == "atom":
                continue
            key = f"{style.category}:{style.name}"
            potential = resolve(key)
            if potential is None:
                raise ValueError(
                    f"no molpot potential implements {key!r}; registered: {registered()}"
                )
            members[key] = potential.from_style(style, forcefield=native)
        return cls(members)

    def graph_energy(
        self,
        frame: TensorDictBase,
        params: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
        *,
        styles: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Energy per graph ``(B,)`` of style members at passed parameters, nothing written.

        Args:
            frame: The batch every member reads.
            params: Per style, that member's parameters; a member missing here
                uses its carried table.
            styles: The members to price, or ``None`` for every member. A
                fixed tuple, so a traced call stays straight-line code.

        Raises:
            ValueError: The collection is empty, ``params`` names a style it
                does not hold, or ``styles`` is empty or names one it does
                not hold.
        """
        if not len(self):
            raise ValueError("an empty Potentials prices nothing")
        params = {} if params is None else params
        unknown = [key for key in params if key not in self]
        if unknown:
            raise ValueError(f"params for {unknown}, which this Potentials does not hold")
        if styles is None:
            chosen = tuple(self.keys())
        else:
            chosen = tuple(styles)
            missing = [key for key in chosen if key not in self]
            if not chosen or missing:
                raise ValueError(
                    f"styles names {missing or 'nothing'}; this Potentials holds "
                    f"{tuple(self.keys())}"
                )
        total: torch.Tensor | None = None
        for key in chosen:
            energy = self[key].graph_energy(frame, **params.get(key, {}))
            total = energy if total is None else total + energy
        assert total is not None
        return total

    def atom_energy(
        self,
        frame: TensorDictBase,
        params: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
        *,
        styles: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Energy per atom ``(N,)``: every member's terms split equally over their atoms.

        The partition LAMMPS ``compute pe/atom`` uses; summed over a graph's
        atoms it is that graph's :meth:`graph_energy`. The deployment
        contract (``molix.deploy``) partitions a domain's energy by it.

        Args:
            frame: As :meth:`graph_energy`.
            params: As :meth:`graph_energy`.
            styles: As :meth:`graph_energy`.
        """
        params = {} if params is None else params
        chosen = tuple(self.keys()) if styles is None else tuple(styles)
        total: torch.Tensor | None = None
        for key in chosen:
            energy = self[key].atom_energy(frame, **params.get(key, {}))
            total = energy if total is None else total + energy
        assert total is not None
        return total
