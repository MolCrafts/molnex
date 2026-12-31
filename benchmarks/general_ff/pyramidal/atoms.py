"""Pure electrostatic atom metadata for the full 12-element R1 domain."""

from __future__ import annotations

import molpy as mp

from native_rank import export
from nonbonded.pair_export import MASS, geometry
from reference import ELEMENTS


def element(z):
    if z not in ELEMENTS:
        raise ValueError("Outside R1 chemical domain")
    return mp.Element.by_number(int(z)).symbol, MASS.get(z, mp.Element.by_number(int(z)).mass)


def data(tables, xyz, on):
    """Assign a distinct Tinker site type to every copy of a template."""
    for t in tables.values():
        if not set(t["z"]) <= set(ELEMENTS):
            raise ValueError("Outside R1 chemical domain")
    return geometry(tables, xyz, on, names=tables)


def permanent(tables):
    """Only permanent moments, with no induction or van der Waals energy."""
    for t in tables.values():
        if not set(t["z"]) <= set(ELEMENTS):
            raise ValueError("Outside R1 chemical domain")
    return export.parameters(
        {key: {k: t[k] for k in ("z", "bonds", "q", "frames")} for key, t in tables.items()}
    )
