"""One molecule's Fugue parameters as a typed molpy pair, written for MD engines.

Fugue's coul-only form (``FugueTerms(vdw="lj")``) is the AMBER functional form
term by term: harmonic bonds and angles, a periodic proper series, a ``cvff``
improper (``k [1 + sign·cos(n φ)]``, the centre first), Lennard-Jones 12-6 with
Lorentz-Berthelot mixing and Coulomb, with 1-4 pairs scaled by ``spec.lj_14``
and ``spec.coulomb_14``. :class:`FugueExport` reads the parameters a forward
pass writes into the batch's ``topology`` namespaces
(:meth:`~molzoo.fugue.potential.Fugue.energy`) and hands one molecule's rows to
molpy, whose styles state the same energies in the same units (LAMMPS's ``K``
without ½, degrees): no number converts.

**Every atom and every term is its own type.** Fugue predicts each term from
its own environment, so two bonds between equal atom types need not share a
force constant, and OpenMM applies a term by its atoms' type tuple.

Fugue is a gas-phase model: every pair is summed. LAMMPS has no untruncated
Coulomb style, so the pair styles declare ``cutoff`` (default 100 Å); the
export refuses a molecule whose span reaches it, where the truncation would
bite. In OpenMM the summation is a ``createSystem`` argument
(``nonbondedMethod=NoCutoff``).

The exp6 / polarizable modes have no standard engine form and are not exported.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from molpy import Element, Frame, Topology
from molpy.ff.forcefield import ForceField
from molpy.io import write_lammps_inputs
from molpy.io.openmm_xml import OpenmmXmlWriter
from tensordict import TensorDictBase

from molpot.potentials.elec.prefactors import kcalmol_A

from .potential import Fugue

__all__ = ["FugueExport"]

_ENDS = ("atomi", "atomj", "atomk", "atoml")

#: Per ``topology`` namespace: molpy's block, style category and style, the
#: number of atoms a term spans, its label prefix and its parameters.
_BONDED = {
    "bonds": ("bonds", "bond", "harmonic", 2, "b", ("k", "r0")),
    "angles": ("angles", "angle", "harmonic", 3, "a", ("k", "theta0")),
    "propers": ("dihedrals", "dihedral", "periodic", 4, "d", ("k", "periodicity", "phase")),
    "impropers": ("impropers", "improper", "cvff", 4, "i", ("k", "sign", "periodicity")),
}


def _labels(prefix: str, count: int) -> list[str]:
    """``count`` type names of one length, so that sorting them keeps their order."""
    width = len(str(max(1, count)))
    return [f"{prefix}{i + 1:0{width}d}" for i in range(count)]


def _row(params: Mapping[str, np.ndarray], row: int) -> dict[str, float]:
    """One term's parameters; a series becomes ``name1 … namem``."""
    values: dict[str, float] = {}
    for name, column in params.items():
        entry = column[row]
        if np.ndim(entry) == 0:
            values[name] = float(entry)
        else:
            values.update({f"{name}{m + 1}": float(x) for m, x in enumerate(entry)})
    return values


class FugueExport:
    """One molecule of a priced Fugue batch: its structure, its force field, its files.

    Args:
        frame: A batch after ``model.energy`` (or ``model(frame)``), which
            wrote every parameter into ``topology``.
        model: The coul-only Fugue that priced ``frame``.
        molecule: The molecule's slot in the batch.
        conformer: Which of its conformer slots gives the structure's positions.
        cutoff: Pair cutoff (Å) of the exported pair styles; it must exceed the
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
        molecules = topo["graphs"].batch_size[0]
        conformers = frame["graphs"].batch_size[0] // molecules
        capacity = topo["atoms"].batch_size[0] // molecules
        self._topo = topo
        self._molecules = molecules
        self._molecule = molecule
        self._offset = molecule * capacity
        live = topo["atoms", "mask"][self._slot("atoms")]
        self._n = int(live.sum())
        if not bool(live[: self._n].all()):
            raise ValueError("a molecule's live atoms must come first in its slot")
        row = (molecule * conformers + conformer) * capacity
        self._pos = frame["atoms", "pos"][row : row + self._n].detach().cpu().double()
        span = float(torch.cdist(self._pos, self._pos).max())
        if span >= cutoff:
            raise ValueError(f"the molecule spans {span:.1f} Å, not under the {cutoff} Å cutoff")

    def _slot(self, namespace: str) -> slice:
        """The rows of ``topology[namespace]`` that belong to this molecule."""
        capacity = self._topo[namespace, "mask"].shape[0] // self._molecules
        return slice(self._molecule * capacity, (self._molecule + 1) * capacity)

    def _column(self, namespace: str, name: str) -> np.ndarray:
        """One column of this molecule's live rows."""
        rows = self._slot(namespace)
        keep = self._topo[namespace, "mask"][rows]
        return self._topo[namespace, name][rows][keep].detach().cpu().double().numpy()

    def _ends(self, namespace: str, arity: int) -> np.ndarray:
        """``(M, arity)`` molecule-local atom rows of the live terms."""
        rows = self._slot(namespace)
        keep = self._topo[namespace, "mask"][rows]
        if namespace == "bonds":
            index = self._topo[namespace, "bond_index"][:, rows][:, keep].T
        else:
            index = torch.stack([self._topo[namespace, e][rows][keep] for e in _ENDS[:arity]], -1)
        return (index.long() - self._offset).cpu().numpy()

    def parameterize(self) -> tuple[Frame, ForceField]:
        """The molecule as molpy data: ``(structure, forcefield)``.

        The structure carries positions, charges, masses, the four bonded
        blocks and the special pairs, each row naming its own type; the force
        field carries Fugue's styles, one row per term.
        """
        field = ForceField(name="fugue", units="real")
        field.set_special_bonds(
            lj=(0.0, 0.0, self.spec.lj_14), coul=(0.0, 0.0, self.spec.coulomb_14)
        )
        structure = Frame()
        structure.coords = self._pos.numpy()
        atoms = structure["atoms"]
        labels = _labels("t", self._n)
        numbers = self._column("atoms", "Z").astype(np.int64)
        elements = [Element.by_number(int(z)) for z in numbers]
        masses = np.array([element.mass for element in elements])
        atoms["id"] = np.arange(1, self._n + 1)
        atoms["mol_id"] = np.ones(self._n, dtype=np.int64)
        atoms["type"] = np.array(labels)
        atoms["element"] = np.array([element.symbol for element in elements])
        atoms["mass"] = masses
        atoms["charge"] = self._column("atoms", "charge")
        atom_style = field.def_style("atom", "full")
        types = [atom_style.def_type(t, mass=m) for t, m in zip(labels, masses, strict=True)]
        for namespace, (block, category, style_name, arity, prefix, names) in _BONDED.items():
            ends = self._ends(namespace, arity)
            if not len(ends):
                continue
            params = {name: self._column(namespace, name) for name in names}
            style = field.def_style(category, style_name)
            rows = _labels(prefix, len(ends))
            for row, label in enumerate(rows):
                style.def_type(label, *(types[a] for a in ends[row]), **_row(params, row))
            structure[block] = {end: ends[:, m] for m, end in enumerate(_ENDS[:arity])}
            structure[block]["type"] = np.array(rows)
        lj = field.def_style(
            "pair", "lj/cut", params={"cutoff": self.cutoff, "mixing": "arithmetic"}
        )
        epsilon, sigma = self._column("atoms", "epsilon"), self._column("atoms", "sigma")
        for row, label in enumerate(labels):
            lj.def_type(label, types[row], epsilon=float(epsilon[row]), sigma=float(sigma[row]))
        field.def_style(
            "pair",
            "coul/cut",
            params={"cutoff": self.cutoff, "coulomb": kcalmol_A, "dielectric": 1.0},
        )
        structure["pairs"] = Topology.from_frame(structure).pairs_block()
        return structure, field

    def write_lammps(self, directory: str | Path) -> dict[str, Path]:
        """Write a LAMMPS deck through :func:`molpy.io.write_lammps_inputs`.

        Returns:
            The written paths, keyed as molpy names them (``input``, ``data``, …).
        """
        structure, field = self.parameterize()
        return write_lammps_inputs(
            Path(directory), frame=structure, forcefield=field, prefix="molecule", units="real"
        )

    def write_openmm(self, path: str | Path) -> Path:
        """Write an OpenMM ForceField XML with the molecule's residue template.

        Returns:
            The written path.
        """
        structure, field = self.parameterize()
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        OpenmmXmlWriter().write_system(dest, field, structure)
        return dest
