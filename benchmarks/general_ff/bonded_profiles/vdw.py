"""Graph-only initial scales and transferable LJ tables for the compact point path."""

from __future__ import annotations

import molpy as mp
import numpy as np

# Experimental initialization in angstrom and kcal/mol. These deliberately rounded
# values are part of this fit definition. No atom types or tables are read from a host.
ANCHORS = {
    "H.C": (2.52, 0.022),
    "H.pi": (2.42, 0.021),
    "H.N": (1.30, 0.014),
    "H.O": (0.85, 0.012),
    "H.S": (1.95, 0.021),
    "H.other": (2.35, 0.022),
    "B": (3.53, 0.090),
    "C": (3.42, 0.094),
    "C.ar": (3.41, 0.089),
    "C.pi": (3.37, 0.092),
    "C.O": (3.34, 0.095),
    "C.sp": (3.34, 0.092),
    "N": (3.28, 0.157),
    "N.pi": (3.25, 0.155),
    "N.ar": (3.24, 0.155),
    "N.sp": (3.23, 0.161),
    "O": (3.02, 0.166),
    "O.H": (3.03, 0.170),
    "O.pi": (2.98, 0.183),
    "O.water": (3.14, 0.158),
    "F": (3.01, 0.061),
    "Si": (3.89, 0.163),
    "P": (3.74, 0.182),
    "S": (3.57, 0.238),
    "S.O": (3.54, 0.221),
    "Cl": (3.48, 0.241),
    "Br": (3.67, 0.302),
    "I": (3.90, 0.405),
}
NAMES = tuple(ANCHORS)
INDEX = {k: i for i, k in enumerate(NAMES)}
INITIAL = np.array(list(ANCHORS.values()), dtype=float)
COULOMB = 332.06371  # LAMMPS units real, update.cpp


# Specific environments precede their elemental fallbacks. Use explicit
# hydrogen neighbors here because the encoder requires all atoms to be drawn.
RULES = (
    ("H.pi", "[#1;D1]~[#6;!^3]"),
    ("H.C", "[#1;D1]~[#6]"),
    ("H.N", "[#1;D1]~[#7]"),
    ("H.O", "[#1;D1]~[#8]"),
    ("H.S", "[#1;D1]~[#16]"),
    ("H.other", "[#1;D1]"),
    ("B", "[#5]"),
    ("C.ar", "c"),
    ("C.sp", "[#6;^1]"),
    ("C.O", "[#6;^2]=[#8,#16]"),
    ("C.pi", "[#6;^2]"),
    ("C", "[#6]"),
    ("N.ar", "n"),
    ("N.sp", "[#7;^1]"),
    ("N.pi", "[#7;^2]"),
    ("N", "[#7]"),
    ("O.water", "[#8;D2](~[#1])~[#1]"),
    ("O.H", "[#8]~[#1]"),
    ("O.pi", "[#8;D1]"),
    ("O", "[#8]"),
    ("F", "[#9]"),
    ("Si", "[#14]"),
    ("P", "[#15]"),
    ("S.O", "[#16;!D0;!D1;!D2]~[#8]"),
    ("S", "[#16]"),
    ("Cl", "[#17]"),
    ("Br", "[#35]"),
    ("I", "[#53]"),
)
TYPER = mp.ff.typifier.SmartsTypifier(RULES)


def assign(mol):
    typed = TYPER.typify(mol)
    return np.fromiter(
        map(INDEX.__getitem__, typed.atoms["type"]), dtype=np.int64, count=mol.n_atoms
    )


def mix(a, b, rule):
    if rule == "arithmetic":
        return 0.5 * (a + b)
    if rule == "geometric":
        return np.sqrt(a * b)
    raise ValueError("Unknown mixing rule")


def decode(coeff):
    if set(coeff) != set(NAMES):
        raise ValueError("Incomplete LJ table")
    values = np.array([coeff[k] for k in NAMES], float)
    if (
        values.shape != INITIAL.shape
        or not np.isfinite(values).all()
        or not (
            (values[:, 0] > 0.5).all()
            and (values[:, 0] < 4.8).all()
            and (values[:, 1] > 0).all()
            and (values[:, 1] < 1.5).all()
        )
    ):
        raise ValueError("Unphysical LJ table")
    return values
