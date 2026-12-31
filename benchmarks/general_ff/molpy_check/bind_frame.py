"""Offline R1 charge binding for a MolPy Frame with explicit atom and molecule IDs.

Use before compiling the potential. Recompile any cached evaluator and start a new
run, since an earlier force evaluation belongs to the old charges. Neither model
weights nor a simulation driver are imported here.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from bind_charges import checksum, load, mapping

if TYPE_CHECKING:
    from molpy.core import Frame

R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
PROFILES = {"b8m": "effective", "b8m-physical": "point"}


def integers(block, key, *, minimum=1):
    if key not in block.keys():
        raise ValueError(f"Missing column {key}")
    values = np.asarray(block[key])
    if values.dtype.kind not in "iu" or values.ndim != 1 or np.any(values < minimum):
        raise ValueError(f"Invalid {key} column")
    return values


def elements(atoms, type_elements):
    explicit = integers(atoms, "atomic_number") if "atomic_number" in atoms.keys() else None
    if type_elements is None:
        if explicit is None:
            raise ValueError("Supply atomic_number or a mapping from type_id to atomic number")
        return explicit
    types = {}
    for key, value in type_elements.items():
        if (
            type(key) not in (int, str)
            or not str(key).isascii()
            or not str(key).isdigit()
            or str(key) != str(int(key))
            or int(key) < 1
            or int(key) in types
            or type(value) is not int
            or not 1 <= value <= 118
        ):
            raise ValueError("Invalid type-to-element mapping")
        types[int(key)] = value
    z = np.array([types.get(int(t), 0) for t in integers(atoms, "type_id")])
    if not z.all() or (explicit is not None and not np.array_equal(z, explicit)):
        raise ValueError("Unknown type or conflicting atomic number")
    return z


def aligned(frame, sites, edges, type_elements):
    atoms = frame["atoms"]
    ids = integers(atoms, "id")
    z = elements(atoms, type_elements)
    mols = integers(atoms, "mol_id")
    if len(ids) != len(sites) or not np.array_equal(np.sort(ids), np.arange(1, len(ids) + 1)):
        raise ValueError("Incomplete or repeated atom IDs")
    q = np.empty(len(ids), dtype=np.float64)
    by_copy, by_molecule = {}, {}
    for i, (atom, mol, element) in enumerate(zip(ids, mols, z, strict=True)):
        expected, charge, template, copy, _ = sites[int(atom)]
        if expected != element:
            raise ValueError(f"Wrong element for atom {atom}")
        key = (template, copy)
        if by_copy.setdefault(key, mol) != mol or by_molecule.setdefault(mol, key) != key:
            raise ValueError("Molecule IDs do not match template copies")
        q[i] = charge
    remaining = set(edges)
    if "bonds" in frame.keys() and frame["bonds"].n_rows:
        bonds = frame["bonds"]
        left = integers(bonds, "atomi", minimum=0)
        right = integers(bonds, "atomj", minimum=0)
        for u, v in zip(left, right, strict=True):
            if u >= len(ids) or v >= len(ids):
                raise ValueError("Bond endpoint outside atom rows")
            pair = tuple(sorted((int(ids[u]), int(ids[v]))))
            if pair not in remaining:
                raise ValueError("Duplicate or unexpected covalent bond")
            remaining.remove(pair)
    if remaining:
        raise ValueError("Missing covalent bonds")
    return q


def with_r1_charges(
    frame: Frame, table: Path, *, type_elements: dict[int | str, int] | None = None
) -> Frame:
    """Return a copy with the exported charge (electron units) in atoms.charge.

    Use the atom IDs from the export request, positive molecule IDs, and either
    atomic_number or an explicit type_id mapping. Check chemistry, bond orders,
    protonation and the host force-field conventions before calling this function.
    """
    table = Path(table)
    sites, edges, receipt = mapping(table)
    raw = (table / "export.json").read_bytes()
    report = load(raw)
    net = report.get("subnetwork") or {}
    model = report["model"]
    if (
        checksum(raw) != receipt
        or model not in PROFILES
        or report["profile"] != "lammps-real-fixed-table-v1"
        or report.get("variant") != "charge_table"
        or report.get("weight_manifest") != R1
        or net.get("manifest") != R1
        or net.get("arm") != "b8m"
        or net.get("profile") != PROFILES[model]
        or sorted({s[0] for s in sites.values()}) != net.get("elements")
        or report.get("flags") != {"permanent_rank": 0, "polarization": False, "penetration": False}
    ):
        raise ValueError("Expected an R1 fixed-charge export")
    q = aligned(frame, sites, edges, type_elements)
    result = frame.copy()
    result["atoms"]["charge"] = q
    if not np.array_equal(q, result["atoms"]["charge"]):
        raise ValueError("The charge column must preserve the exported double precision")
    return result
