"""One molecule's Fugue parameters as a molpy force field, written for MD engines.

Fugue's coul-only form (``FugueTerms(vdw="lj")``) is the AMBER functional form
term by term: harmonic bonds and angles, a periodic proper series, a periodic
improper (``k [1 + sign·cos(n φ)]``, the centre first), Lennard-Jones 12-6 with
Lorentz-Berthelot mixing and Coulomb, with 1-4 pairs scaled by ``spec.lj_14``
and ``spec.coulomb_14``. :class:`FugueExport` reads the parameters a forward
pass writes into the batch's ``topology`` namespaces
(:meth:`~molzoo.fugue.potential.Fugue.energy`) and hands one molecule's rows to
:class:`~molpot.forcefield.ForceField` — a molpy ``ForceField`` — whose
:meth:`~molpot.forcefield.ForceField.realize` registers the types that
:mod:`molpy.io` writes:

* **LAMMPS** (:meth:`FugueExport.write_lammps`): the data file and bonded
  include through :class:`molix.ff_export.LammpsWriter`, the nonbonded block
  through :class:`molix.ff_export.LammpsAdapter` (every ``i ≤ j`` pair written,
  mixed by the model's own rule), and a ``run 0`` input deck.
* **OpenMM** (:meth:`FugueExport.write_openmm`): a ForceField XML with one
  residue template, through ``molpy.io.openmm_xml.OpenmmXmlWriter``.

Conversions (Fugue term → container table): bond and angle ``k`` double (Fugue
prices LAMMPS's ``K``, no ½; the container stores the ½-convention ``k``),
``θ₀`` and every phase go from degrees to radians; impropers stay
``improper:cvff`` (``k``, ``sign``, ``n``, centre first).

Fugue is a gas-phase model: every pair is summed. LAMMPS has no untruncated
Coulomb style, so the deck declares ``cutoff`` (default 100 Å) on both pair
terms and runs with shrink-wrapped, non-periodic boundaries; the export refuses
a molecule whose span reaches the cutoff, where the truncation would bite. The
OpenMM XML carries no summation method at all — molrs writes the charges alone
and the method is a ``createSystem`` argument (``nonbondedMethod=NoCutoff``).

The exp6 / polarizable modes have no standard engine form and are not exported.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
from molpy import Element
from tensordict import TensorDict, TensorDictBase

from molix.ff_export import LammpsAdapter, LammpsWriter
from molpot.forcefield import ForceField
from molpot.ir.scaling import ExclusionScales, NonbondedScaling

from .potential import Fugue

__all__ = ["FugueExport"]


class FugueExport:
    """One molecule of a priced Fugue batch: its force field, its system, its files.

    Args:
        frame: A batch after ``model.energy`` (or ``model(frame)``), which
            wrote every parameter into ``topology``.
        model: The coul-only Fugue that priced ``frame``.
        molecule: The molecule's slot in the batch.
        conformer: Which of its conformer slots gives the system's positions.
        cutoff: Pair cutoff (Å) the LAMMPS deck declares; it must exceed the
            molecule's span so that the truncated sum is the full one.

    Raises:
        ValueError: ``model`` prices a mode other than coul-only LJ, the
            molecule's live atoms do not lead its slot, or its span reaches
            ``cutoff``.
    """

    def __init__(
        self,
        frame: TensorDictBase,
        model: Fugue,
        molecule: int = 0,
        conformer: int = 0,
        cutoff: float = 100.0,
    ) -> None:
        if not model.price_lj:
            raise ValueError("only the coul-only (LJ) form has an engine spelling")
        topo = frame["topology"]
        self.spec = model.fugue_spec
        self.cutoff = cutoff
        B = topo["graphs"].batch_size[0]
        K = frame["graphs"].batch_size[0] // B
        A = topo["atoms"].batch_size[0] // B
        self._atoms = slice(molecule * A, (molecule + 1) * A)
        self._offset = molecule * A
        live = topo["atoms", "mask"][self._atoms]
        self._n = int(live.sum())
        if not bool(live[: self._n].all()):
            raise ValueError("a molecule's live atoms must come first in its slot")
        self._topo = topo
        self._B = B
        self._molecule = molecule
        row = (molecule * K + conformer) * A
        self._pos = frame["atoms", "pos"][row : row + self._n].detach().double()
        span = float(torch.cdist(self._pos, self._pos).max())
        if span >= cutoff:
            raise ValueError(f"the molecule spans {span:.1f} Å, not under the {cutoff} Å cutoff")

    def _rows(self, ns: str) -> TensorDictBase:
        """``topology[ns]``'s live rows of this molecule."""
        block = self._topo[ns]
        cap = block["mask"].shape[0] // self._B
        rows = slice(self._molecule * cap, (self._molecule + 1) * cap)
        keep = block["mask"][rows]
        return TensorDict(
            {k: v[rows][keep] for k, v in block.items() if k != "bond_index" and v.ndim >= 1},
            batch_size=[int(keep.sum())],
        )

    def _bonds(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The live bonds' ``(2, M)`` local index and their ``k`` / ``r0`` rows."""
        block = self._topo["bonds"]
        cap = block["mask"].shape[0] // self._B
        rows = slice(self._molecule * cap, (self._molecule + 1) * cap)
        keep = block["mask"][rows]
        index = block["bond_index"][:, rows][:, keep] - self._offset
        return index.long(), {"k": block["k"][rows][keep], "r0": block["r0"][rows][keep]}

    def _index(self, ns: str, columns: tuple[str, ...]) -> dict[str, torch.Tensor]:
        rows = self._rows(ns)
        return {c: (rows[c] - self._offset).long() for c in columns}

    def _scaling(self) -> NonbondedScaling:
        return NonbondedScaling(
            charge=ExclusionScales(0.0, 0.0, self.spec.coulomb_14),
            lj=ExclusionScales(0.0, 0.0, self.spec.lj_14),
        )

    def _tables(self) -> dict[str, dict[str, torch.Tensor]]:
        """Every ``with_params`` table of the molecule, in the container's conventions."""
        atoms = self._topo["atoms"][self._atoms][: self._n]
        _, bond = self._bonds()
        bonds = {"k": 2.0 * bond["k"].double(), "r0": bond["r0"].double()}
        angles = self._rows("angles")
        propers = self._rows("propers")
        impropers = self._rows("impropers")
        sign = impropers["sign"].double()
        return dict(
            atoms={
                "charge": atoms["charge"].double(),
                "sigma": atoms["sigma"].double(),
                "epsilon": atoms["epsilon"].double(),
            },
            bonds=bonds,
            angles={
                "k": 2.0 * angles["k"].double(),
                "theta0": torch.deg2rad(angles["theta0"].double()),
            },
            propers={
                "k": propers["k"].double(),
                "periodicity": propers["periodicity"].round().long(),
                "phase": torch.deg2rad(propers["phase"].double()),
            },
            impropers={
                "k": impropers["k"].double(),
                "sign": sign,
                "periodicity": impropers["periodicity"].double(),
            },
        )

    def _field(self, coulomb: str, *, impropers: bool = True) -> ForceField:
        """The molecule's field: Fugue's styles, ``coulomb`` the Coulomb style's name.

        Impropers are ``improper:cvff`` — Fugue's own form, centre first, the
        dihedral ``(c, i, j, k)`` — which molrs states for LAMMPS (``cvff``)
        and OpenMM (a ``charmm``-ordered custom torsion). The container's
        ``improper:periodic`` would be another dihedral (``(i, c, j, k)``).
        """
        field = ForceField(name="fugue", nonbonded_scaling=self._scaling())
        field.def_atomstyle("full")
        field.def_bondstyle("harmonic")
        field.def_anglestyle("harmonic")
        field.def_dihedralstyle("periodic")
        field.def_improperstyle("cvff")
        field.def_pairstyle("lj/cut", cutoff=self.cutoff, mixing="lorentz-berthelot")
        field.def_pairstyle(coulomb, cutoff=self.cutoff)
        tables = self._tables()
        if not impropers:
            del tables["impropers"]
        return field.with_params(**tables)

    def forcefield(self) -> ForceField:
        """The molecule's molpot :class:`~molpot.forcefield.ForceField`, one row per term.

        Both pair styles carry :attr:`cutoff`, which is what the LAMMPS adapter
        spells as ``lj/cut/coul/cut``.
        """
        return self._field("coulomb")

    def system(self) -> TensorDict:
        """The molecule's system: ``atoms`` (``Z``, ``pos`` Å) and its bonded topology."""
        atoms = self._topo["atoms"][self._atoms][: self._n]
        bond_index, _ = self._bonds()
        return TensorDict(
            {
                "atoms": TensorDict(
                    {"Z": atoms["Z"].long(), "pos": self._pos},
                    batch_size=[self._n],
                ),
                "bonds": TensorDict({"bond_index": bond_index}, batch_size=[]),
                "angles": TensorDict(
                    self._index("angles", ("atomi", "atomj", "atomk")),
                    batch_size=[self._rows("angles").batch_size[0]],
                ),
                "propers": TensorDict(
                    self._index("propers", ("atomi", "atomj", "atomk", "atoml")),
                    batch_size=[self._rows("propers").batch_size[0]],
                ),
                "impropers": TensorDict(
                    self._index("impropers", ("atomi", "atomj", "atomk", "atoml")),
                    batch_size=[self._rows("impropers").batch_size[0]],
                ),
            },
            batch_size=[],
        )

    def masses(self) -> list[float]:
        """Per-atom masses in amu, from molpy's element table."""
        return [float(Element.by_number(int(z)).mass) for z in self.system()["atoms", "Z"]]

    def write_lammps(self, directory: str | Path) -> Path:
        """Write ``molecule.data``, ``bonded.in``, ``pair.in`` and ``in.lammps``.

        ``in.lammps`` is ``units real``, ``atom_style full``, shrink-wrapped
        non-periodic boundaries, the three files, and ``run 0`` with a dump of
        the forces — the single-point the parity check reads.

        Returns:
            The input deck's path.
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        field, system, masses = self.forcefield(), self.system(), self.masses()
        types = field.assign_types(system, masses=masses)
        # Plain type numbers: the KOKKOS (GPU) package refuses label maps.
        writer = LammpsWriter(numeric_types=True)
        writer.write_data(out / "molecule.data", system, types=types, masses=masses)
        writer.write_settings(
            out / "bonded.in", field, system, types=types, masses=masses, skip_pair_style=True
        )
        writer.write_pair_block(
            out / "pair.in",
            # The pair block reads the nonbonded IR; cvff impropers have no IR bag.
            LammpsAdapter(pbc=False).translate(self._field("coulomb", impropers=False).to_ir()),
            types=types,
        )
        deck = out / "in.lammps"
        deck.write_text(
            "\n".join(
                (
                    "units real",
                    "atom_style full",
                    "boundary s s s",
                    "bond_style harmonic",
                    "angle_style harmonic",
                    "dihedral_style fourier",
                    "improper_style cvff",
                    "read_data molecule.data",
                    "include bonded.in",
                    "include pair.in",
                    "thermo_style custom step pe ebond eangle edihed eimp evdwl ecoul elong",
                    "thermo_modify format float %.12g",
                    "dump forces all custom 1 forces.dump id fx fy fz",
                    "dump_modify forces sort id format float %.12g",
                    "run 0",
                    "",
                )
            )
        )
        return deck

    def write_openmm(self, path: str | Path) -> Path:
        """Write an OpenMM ForceField XML with the molecule's residue template.

        molrs's OpenMM writer spells Coulomb from ``coul/cut`` (as the charges
        alone; the summation method is a ``createSystem`` argument) and has no
        spelling for the generic ``pair:coulomb`` the container declares, so
        the field written here declares ``coul/cut`` in its place. molnex keeps
        pair-style options on its own side, so the two molpy pair styles are
        given theirs here: the cutoff and molrs's name of the
        Lorentz-Berthelot rule, ``arithmetic``. Every other style and table is
        the container's.

        **Every atom is its own type.** OpenMM applies a ForceField XML's
        bonded terms by matching atom-class tuples, so two bonds between atoms
        of the same two types get one force constant; Fugue predicts every term
        from its own environment, and atoms whose (charge, σ, ε) coincide need
        not share their bonds' parameters. With one type per atom each term's
        class tuple names exactly its atoms, in their stored order — which also
        pins the improper's centre-first order under OpenMM's ``charmm``
        matching. LAMMPS, which types every term individually, keeps the
        condensed typing (:meth:`write_lammps`).

        Returns:
            The written path.
        """
        from molpy.io.openmm_xml import OpenmmXmlWriter

        field = self._field("coul/cut")
        system, masses = self.system(), self.masses()
        types = field.assign_types(system, masses=masses)

        def own(prefix: str, count: int) -> tuple[tuple[int, ...], tuple[str, ...]]:
            width = len(str(max(1, count)))
            return tuple(range(count)), tuple(f"{prefix}{i + 1:0{width}d}" for i in range(count))

        atom_type, atom_labels = own("t", len(types.atom_type))
        bond_type, bond_labels = own("b", len(types.bond_type))
        angle_type, angle_labels = own("a", len(types.angle_type))
        proper_type, proper_labels = own("d", len(types.proper_type))
        improper_type, improper_labels = own("i", len(types.improper_type))
        types = dataclasses.replace(
            types,
            atom_type=atom_type,
            atom_labels=atom_labels,
            bond_type=bond_type,
            bond_labels=bond_labels,
            angle_type=angle_type,
            angle_labels=angle_labels,
            proper_type=proper_type,
            proper_labels=proper_labels,
            improper_type=improper_type,
            improper_labels=improper_labels,
        )
        frame = LammpsWriter().to_frame(system, types=types, masses=masses)
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        realized = field.clone().realize(system, masses=masses, types=types)
        realized.get_style("pair", "lj/cut").set(cutoff=self.cutoff, mixing="arithmetic")
        realized.get_style("pair", "coul/cut").set(cutoff=self.cutoff)
        OpenmmXmlWriter().write_system(dest, realized, frame)
        return dest
