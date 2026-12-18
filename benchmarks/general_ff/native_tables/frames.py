"""Typed molecular components and round trips through MolPy's LAMMPS codec."""

from __future__ import annotations

from io import BytesIO

import molpy as mp
import numpy as np

TINKER = str(mp.core.keys.TINKER_TYPE)


def encode(frame, *, amoeba, type_labels=None, atom_sections=None):
    """Write a full-precision structure, checking every declared column on readback."""
    if "lammps_coeffs_text" in frame.meta:
        raise ValueError("Inline coefficients require the force-field writer")
    style = "amoeba" if amoeba else "full"
    raw = bytearray()
    output = frame
    for block in ("atoms", "bonds", "angles", "dihedrals", "impropers"):
        if (
            block in frame
            and "type_id" in frame[block]
            and "type" in frame[block]
            and block.removesuffix("s") + "_type_labels" in frame.meta
        ):
            # An existing native ID determines the coefficient row. Preserve
            # the input inventory, then check every label against the reread ID.
            if output is frame:
                output = frame.copy()
            del output[block]["type"]
    extra = {"atom_sections": atom_sections} if atom_sections else {}
    mp.io.write_lammps_data(
        raw, output, atom_style=style, units="real", type_labels=type_labels, **extra
    )
    check = mp.io.read_lammps_data(bytes(raw), atom_style=style, **extra)
    if type_labels:
        for block, labels in type_labels.items():
            np.testing.assert_array_equal(
                check[block]["type"], [labels[int(i) - 1] for i in frame[block]["type_id"]]
            )
    for name in ("atoms", "bonds", "angles", "dihedrals", "impropers"):
        if name not in frame:
            continue
        for k in frame[name].keys():
            np.testing.assert_array_equal(check[name][k], frame[name][k])
    np.testing.assert_array_equal(check.box.matrix, frame.box.matrix)
    np.testing.assert_array_equal(check.box.origin, frame.box.origin)
    return bytes(raw)


def isolated(
    positions,
    groups,
    kinds,
    charges,
    masses,
    half_width,
    *,
    bonds=(),
    tinker=None,
    inventory=None,
):
    """Construct nonperiodic site groups, including groups without bonded forces.

    Masses are indexed by the original positive type number, starting at one.
    A declared inventory retains types absent from the current cluster.
    """
    xyz = np.asarray(positions, dtype=float)
    mol = np.asarray(groups)
    typ = np.asarray(kinds)
    q = np.asarray(charges, dtype=float)
    mass = np.asarray(masses, dtype=float)
    n = len(mol)
    if (
        n < 1
        or xyz.shape != (n, 3)
        or mol.shape != (n,)
        or typ.shape != (n,)
        or q.shape != (n,)
        or mass.ndim != 1
        or not len(mass)
        or any(a.dtype.kind not in "iu" or a.min() < 1 for a in (typ, mol))
        or typ.max() > len(mass)
        or not np.isfinite(half_width)
        or any(not np.isfinite(a).all() for a in (xyz, q, mass))
        or mass.min() <= 0
        or np.max(np.abs(xyz)) >= half_width
    ):
        raise ValueError("Invalid isolated sites, masses or box")
    if inventory is None and len(np.unique(typ)) != len(mass):
        raise ValueError("Missing type inventory")
    ids = np.arange(1, n + 1, dtype=np.uint64)
    atoms = dict(
        id=ids,
        mol_id=mol.astype(np.uint64),
        type_id=typ.astype(np.uint64),
        charge=q,
        mass=mass[typ - 1],
    )
    if tinker is not None:
        t = np.asarray(tinker)
        if t.dtype.kind not in "iu" or t.shape != (n,) or t.min() < 1:
            raise ValueError("Invalid Tinker types")
        atoms[TINKER] = t.astype(np.uint64)
    box = mp.Box.cube(2 * half_width, origin=[-half_width] * 3, pbc=[False] * 3)
    f = mp.Frame(blocks={"atoms": atoms}, box=box)
    f.coords = np.ascontiguousarray(xyz)
    if len(bonds):
        edges = np.asarray(bonds)
        if (
            edges.dtype.kind not in "iu"
            or edges.shape != (len(bonds), 2)
            or np.any(edges < 0)
            or np.any(edges >= n)
        ):
            raise ValueError("Invalid isolated bond rows")
        i, j = edges.T
        if (
            np.any(mol[i] != mol[j])
            or np.any(i == j)
            or len(np.unique(np.sort(edges, axis=1), axis=0)) != len(edges)
        ):
            raise ValueError("Invalid isolated bond identity")
        f["bonds"] = dict(
            atomi=i.astype(np.uint64),
            atomj=j.astype(np.uint64),
            type_id=np.ones(len(i), dtype=np.uint64),
        )
    labels = None
    if inventory is not None:
        names = list(inventory)
        if len(set(names)) != len(names) or len(names) != len(mass):
            raise ValueError("Ambiguous type inventory")
        labels = {"atoms": names}
        f.meta["lammps_type_masses"] = dict(zip(names, mass.tolist(), strict=True))
    return encode(f, amoeba=tinker is not None, type_labels=labels).decode("ascii")


def cluster(parts, positions, *, amoeba, padding):
    """One tuple of type IDs, masses, charges and zero-based bonds per molecule."""
    ids, kinds, masses, charges, edges = [], [], [], [], []
    for molecule, (types, weights, q, bonds) in enumerate(parts, 1):
        n = len(types)
        if not n or len(weights) != n or len(q) != n:
            raise ValueError("Incomplete molecular sites")
        topology = mp.Topology(n)
        for i, j in bonds:
            if not (0 <= i < n and 0 <= j < n) or i == j or topology.are_bonded(i, j):
                raise ValueError("Invalid molecular bond")
            topology.add_bonds([(i, j)])
            edges.append((len(ids) + i, len(ids) + j))
        if topology.n_components != 1:
            raise ValueError("Disconnected molecule")
        ids.extend([molecule] * n)
        kinds.extend(types)
        masses.extend(weights)
        charges.extend(q)
    xyz = np.asarray(positions, dtype=np.float64)
    n = len(ids)
    if (
        not n
        or xyz.shape != (n, 3)
        or not np.isfinite(xyz).all()
        or not np.isfinite(charges).all()
        or not np.isfinite(masses).all()
        or min(masses) <= 0
    ):
        raise ValueError("Invalid coordinates, charges or masses")
    atoms = dict(
        id=np.arange(1, n + 1, dtype=np.uint64),
        type_id=np.asarray(kinds, dtype=np.uint64),
        mol_id=np.asarray(ids, dtype=np.uint64),
        mass=np.asarray(masses, dtype=float),
        charge=np.zeros(n) if amoeba else np.asarray(charges, dtype=float),
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
    )
    if amoeba:
        atoms[TINKER] = atoms["type_id"]
    blocks = {"atoms": atoms}
    if edges:
        i, j = np.asarray(edges, dtype=np.uint64).T
        blocks["bonds"] = dict(atomi=i, atomj=j, type_id=np.ones(len(edges), dtype=np.uint64))
    frame = mp.Frame(blocks=blocks)
    frame.box = mp.Box.bounding(xyz, padding=[padding] * 3, pbc=[False] * 3)
    return encode(frame, amoeba=amoeba).decode("ascii")


IMAGE = ("ix", "iy", "iz")
SITES = ("id", "mol_id", "type_id", "charge", "x", "y", "z")


def counts(frame):
    """Header inventory recorded by the MolPy data reader."""
    return {
        k: int(v) for k, v in (item.split("=") for item in frame.meta["lammps_counts"].split(","))
    }


def sites(frame, *, images=False):
    """Full-style site matrix in data row order, with optional integer images."""
    a = frame["atoms"]
    required = SITES + (IMAGE if images else ())
    if not set(required) <= set(a.keys()):
        raise ValueError("Missing site or image column")
    out = np.column_stack([a[k] for k in required])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite atom data")
    return out


POSITION = ("x", "y", "z")
UNWRAPPED = ("xu", "yu", "zu")
FORCE = ("fx", "fy", "fz")
VELOCITY = ("vx", "vy", "vz")
IDENTITY = SITES[:4]


def numbered(source, n=None):
    """Read full-style sites with explicit consecutive row IDs in a complete cell."""
    f = mp.io.read_lammps_data(source, atom_style="full")
    a = f["atoms"]
    if n is None:
        n = a.n_rows
    if (
        n < 1
        or f.box is None
        or f.meta.get("lammps_box_axes") != "x=1,y=1,z=1"
        or not np.array_equal(a["id"], np.arange(1, n + 1))
        or not np.isfinite(f.box.matrix).all()
        or not np.isfinite(f.box.origin).all()
    ):
        raise ValueError("Expected a complete box and sequential atom IDs")
    sites(f)
    return f


def relocate(source, xyz, *, box=None):
    """Move numbered, unwrapped full-style atoms, preserving all physical columns."""
    x = np.asarray(xyz, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Invalid replacement positions")
    f = numbered(source, len(x))
    if any(k in f["atoms"] for k in IMAGE):
        raise ValueError("Cannot relocate a structure with image flags")
    f.coords = np.ascontiguousarray(x)
    if box is not None:
        f.box = box
    return encode(f, amoeba=False)


def dump_rows(frame, fields, n, *, step=None, pbc=None, box=None, ids=None):
    """Check a MolPy dump frame and project exactly its declared site columns."""
    a = frame["atoms"]
    if (
        (step is not None and frame.meta["timestep"] != step)
        or tuple(a.keys()) != tuple(fields)
        or n < 1
        or a.n_rows != n
        or frame.box is None
        or not np.isfinite(frame.box.matrix).all()
        or not np.isfinite(frame.box.origin).all()
        or (pbc is not None and not np.array_equal(frame.box.pbc, pbc))
        or (box is not None and not frame.box.approx_eq(box, 0.0))
    ):
        raise ValueError("Unexpected dump frame, time, box or columns")
    if "id" in fields:
        expected = np.arange(1, n + 1) if ids is None else ids
        if a["id"].dtype.kind not in "iu" or not np.array_equal(a["id"], expected):
            raise ValueError("Unexpected atom order")
    out = np.column_stack([a[k] for k in fields])
    if out.shape != (n, len(fields)) or out.dtype.kind not in "fiu" or not np.isfinite(out).all():
        raise ValueError("Invalid dump rows")
    return out


def single_dump(path, fields, n, **checks):
    """Read a one-frame native observable or restart without losing extra frames."""
    with mp.io.lammps.LammpsDumpReader(path) as reader:
        if len(reader) != 1:
            raise ValueError("Expected one dump frame")
        return dump_rows(reader[0], fields, n, **checks)


def set_velocity(frame, values):
    """Attach velocities to a numbered, initially stationary site table."""
    a = frame["atoms"]
    v = np.asarray(values, dtype=float)
    n = len(a["id"])
    if any(k in a for k in VELOCITY):
        raise ValueError("Refusing to overwrite existing velocities")
    if (
        v.shape != (n, 3)
        or not np.isfinite(v).all()
        or not np.array_equal(a["id"], np.arange(1, n + 1))
    ):
        raise ValueError("Velocity identity or dimensions")
    for k, col in zip(VELOCITY, v.T, strict=True):
        a[k] = col


def with_velocity(path, values, *, amoeba=True):
    """Read the explicit site identities before attaching velocities in row order."""
    frame = mp.io.read_lammps_data(path, atom_style="amoeba" if amoeba else "full")
    if (TINKER in frame["atoms"]) != amoeba:
        raise ValueError("Unexpected AMOEBA site types")
    set_velocity(frame, values)
    return frame


def check_start(static, moving):
    """Confirm equal periodic structures and one complete velocity triplet per atom."""
    a, b = (mp.io.read_lammps_data(src, atom_style="amoeba") for src in (static, moving))
    if (
        set(a.keys()) != set(b.keys())
        or TINKER not in a["atoms"]
        or any(k in a["atoms"] for k in VELOCITY)
        or not np.array_equal(a.box.matrix, b.box.matrix)
        or not np.array_equal(a.box.origin, b.box.origin)
    ):
        raise ValueError("Different periodic structure")
    for section in a.keys():
        keys = set(a[section].keys())
        if set(b[section].keys()) != keys.union(VELOCITY if section == "atoms" else ()):
            raise ValueError("Different columns or missing velocity")
        if any(not np.array_equal(a[section][k], b[section][k]) for k in keys):
            raise ValueError("Different coordinates, site data or connectivity")
    if not np.isfinite([b["atoms"][k] for k in VELOCITY]).all():
        raise ValueError("Nonfinite velocity")


def check_water(frame, count):
    """Validate the O,H,H map and both intramolecular bonds for each copy."""
    a = frame["atoms"]
    n = 3 * count
    if (
        not count
        or not np.array_equal(a["id"], np.arange(1, n + 1))
        or not np.array_equal(a["mol_id"], np.repeat(np.arange(1, count + 1), 3))
        or not np.array_equal(a["type_id"], np.tile([1, 2, 2], count))
        or "bonds" not in frame
    ):
        raise ValueError("Unexpected water atom identity or topology")
    b = frame["bonds"]
    pairs = np.sort(np.column_stack((b["atomi"], b["atomj"])), axis=1)
    h = np.flatnonzero(np.arange(n) % 3)
    if not np.array_equal(pairs[np.argsort(pairs[:, 1])], np.column_stack((h - h % 3, h))):
        raise ValueError("Expected two O-H bonds per water")


def patch(raw, by_id):
    """Update full-style charge tokens by atom ID and verify all source rows."""
    editor = mp.io.lammps.LammpsChargeEditor(by_id)
    result = b"".join(editor.rewrite(line) for line in BytesIO(raw))
    editor.finish()
    return result


def water_charges(text, old, new, count, *, amoeba):
    """Edit only charge tokens, confirming the unmodified site identities and graph."""
    if len(old) != 3 or len(new) != 3 or abs(sum(new)) > 1e-12:
        raise ValueError("Invalid water charges")
    editor = mp.io.lammps.LammpsChargeEditor(
        {i + 1: new[i % 3] for i in range(count * 3)}, atom_style="amoeba" if amoeba else "full"
    )
    output = b"".join(editor.rewrite(row) for row in BytesIO(text.encode()))
    source = editor.finish()
    check_water(source, count)
    if not np.array_equal(source["atoms"]["charge"], np.tile(old, count)):
        raise ValueError("Wrong original charges")
    return output.decode()


def water_frame(data, count, length, *, amoeba=True):
    """Load numbered, unwrapped water molecules in a cubic periodic cell."""
    f = mp.io.read_lammps_data(data, atom_style="amoeba" if amoeba else "full")
    check_water(f, count)
    a = f["atoms"]
    if (
        f.box is None
        or np.any(f.box.origin)
        or not np.allclose(f.box.matrix, np.eye(3) * length, atol=1e-11, rtol=0)
        or (TINKER in a) != amoeba
        or (amoeba and not np.array_equal(a[TINKER], np.tile([1, 2, 3], count)))
        or any(k in a for k in IMAGE)
        or not np.isfinite(f.coords).all()
        or not np.isfinite(a["charge"]).all()
    ):
        raise ValueError("Unexpected water box, coordinates or Tinker types")
    return f


def move_water(frame, xyz, length):
    """Replace the positions and cell of a checked water frame."""
    x = np.asarray(xyz, dtype=float)
    n = len(frame["atoms"]["id"])
    if (
        x.shape != (n // 3, 3, 3)
        or not np.isfinite(x).all()
        or not np.isfinite(length)
        or length <= 0
    ):
        raise ValueError("Invalid water geometry")
    frame.coords = np.ascontiguousarray(x.reshape(-1, 3))
    frame.box = mp.Box.ortho([length] * 3)
    return encode(frame, amoeba=TINKER in frame["atoms"])
