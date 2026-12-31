"""Render a validated compact table as one isolated LAMMPS single point.

MolPy binds each template's coordinates in map order. Tinker moments and the
optional 39 deformation columns are emitted directly in the final native files.
There is no intermediate deck, model inference, polarization or pair truncation.
"""

from __future__ import annotations

from dataclasses import dataclass

import molpy as mp
import numpy as np

from .. import chemistry
from ..validation import require
from .spec import Mode

_Frames = mp.ff.charge.MultipoleFrames
_GRAPH_AXES = {_Frames.PAIR: "pair", _Frames.NORMAL: "normal", _Frames.LINE: "line"}
# Retain the compact release's isotope-averaged masses in both native files.
_MASS = {
    1: 1.008,
    5: mp.Element.by_number(5).mass,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998403,
    14: mp.Element.by_number(14).mass,
    15: 30.973762,
    16: 32.06,
    17: 35.45,
    35: 79.904,
    53: 126.90447,
}
_SETTINGS = {
    "vdwtype": "BUFFERED-14-7",
    "radiusrule": "CUBIC-MEAN",
    "radiustype": "R-MIN",
    "radiussize": "DIAMETER",
    "epsilonrule": "HHG",
    "dielectric": "1.0",
    "polarization": "MUTUAL",
    "mpole-12-scale": "0",
    "mpole-13-scale": "0",
    "polar-12-scale": "0",
    "polar-13-scale": "0",
    "polar-12-intra": "0",
    "polar-13-intra": "0",
    "direct-11-scale": "0",
    "mutual-11-scale": "1",
    "mpole-14-scale": "0",
    "mpole-15-scale": "0",
    "polar-14-scale": "0",
    "polar-14-intra": "0",
    "polar-15-intra": "0",
}
# LAMMPS read_data limits each line to 256 bytes. These sections hold
# 12 + 12 + 8 + 7 columns without rounding any fitted coefficient.
_SECTIONS = {
    "MNX" + name: [f"mnx_{name}_{i}" for i in range(width)]
    for name, width in (("deform", 12), ("bonds", 12), ("cosA", 8), ("cosB", 7))
}


@dataclass(slots=True)
class _Template:
    row: dict
    neighbors: list
    deformation: np.ndarray | None


def _deformation(row, neighbors, correction):
    """Pack template-local one-based neighbor IDs, lengths and reference cosines."""
    payload = np.zeros((len(neighbors), 39))
    payload[:, 0] = 129
    payload[:, 4] = row["q"]
    payload[:, 5:12] = correction["sites"]
    lengths = {
        tuple(sorted(edge)): r for edge, r in zip(row["bonds"], correction["lengths"], strict=True)
    }
    # The fit's angle order is (center, smaller endpoint, larger endpoint).
    # Each center therefore consumes one contiguous slice of its stored cosines.
    cosines = correction["cosines"]
    start = 0
    for i, adjacent in enumerate(neighbors):
        n = len(adjacent)
        require(1 <= n <= 6, "Invalid deformation valence")
        payload[i, 3] = n
        payload[i, 12 : 12 + n] = np.asarray(adjacent) + 1
        payload[i, 18 : 18 + n] = [lengths[min(i, j), max(i, j)] for j in adjacent]
        width = n * (n - 1) // 2
        payload[i, 24 : 24 + width] = cosines[start : start + width]
        start += width
    require(start == len(cosines) and np.isfinite(payload).all(), "Invalid deformation table")
    return payload


def _check_axes(recipe, xyz):
    code = np.asarray(recipe, dtype=np.int64)
    kind = code[:, 0]
    require(not np.any(kind == _Frames.THREE), "Unsupported three-site axis")
    _, mask = _Frames(code).basis(xyz)
    # Failure of either axis would silently zero a physical moment component.
    transverse = (kind == _Frames.ZX) | (kind == _Frames.PAIR) | (kind == _Frames.BISECT)
    require(
        np.all(mask[..., 2] == (kind != _Frames.NONE)) and np.all(mask[..., 3] == transverse),
        "Singular local axis",
    )


def _check_distances(xyz, owners, space):
    """Check the full finite range and separation in one bounded pass."""
    require(np.all(np.ptp(xyz, axis=0) < 22.0), "Cluster exceeds 22 angstrom")
    size = 128
    for start in range(0, len(xyz), size):
        i = slice(start, start + size)
        for left in range(0, start + 1, size):
            j = slice(left, left + size)
            r = space.pairwise_distances(xyz[i], xyz[j])
            if start == left:
                np.fill_diagonal(r, 1.0)
            require(r.min() > 0.45 and r.max() < 22.0, "Pair outside finite range")
            other = owners[i, None] != owners[None, j]
            require(np.all(r[other] > 1.8), "Intermolecular distance must exceed 1.8 angstrom")


def _bind(book, request, mode, on, graphs):
    require(
        type(request) is dict
        and set(request) == {"steps", "instances"}
        and type(request["steps"]) is int
        and request["steps"] == 0,
        "Use nonperiodic single points with steps=0",
    )
    rows = request["instances"]
    require(type(rows) is list and len(rows) >= 2, "Expected two or more molecular instances")
    context = book["context"]
    keys, points, batches = [], [], {}
    for item in rows:
        require(
            type(item) is dict
            and set(item) == {"template", "atoms"}
            and type(item["template"]) is str
            and item["template"] in context["references"],
            "Invalid template reference",
        )
        key = context["references"][item["template"]]
        atoms = item["atoms"]
        require(type(atoms) is list and all(type(r) is list for r in atoms), "Invalid atom rows")
        x = chemistry.ordered_coordinates(atoms, book["permanent"][key]["z"])
        keys.append(key)
        points.append(x)
        batches.setdefault(key, []).append(x)
    space = mp.Box(mp.core.Cell.undefined())
    templates = {}
    for key, batch in batches.items():
        mol = (
            chemistry.mapped_mol(context["templates"][key])
            if graphs is None
            else graphs.sources[key].molecule
        )
        top = mol.topology()
        row = book["permanent"][key]
        xyz = np.stack(batch) if len(batch) > 1 else batch[0]
        chemistry.validate_covalent(mol, xyz, space=space, topology=top, radii=mol.covalent_radii())
        if mode.rank:
            _check_axes(row["recipe"], xyz)
        neighbors = [sorted(top.neighbors(i)) for i in range(mol.n_atoms)] if mode.rank else []
        extra = _deformation(row, neighbors, book["response"][key]) if on else None
        templates[key] = _Template(row, neighbors, extra)
    xyz = np.concatenate(points)
    owners = np.repeat(np.arange(1, len(points) + 1, dtype=np.uint64), list(map(len, points)))
    _check_distances(xyz, owners, space)
    return [templates[k] for k in keys], xyz, owners


def _moment(row, i, first):
    """Encode symmetry-allowed local moments in the Buckingham convention."""
    kind, a, b, c = row["recipe"][i]
    coeff = row["coeff"][i]
    mx, mz, zz, delta, xz = coeff + [0.0] * (5 - len(coeff))
    keyword = "multipole"
    if kind == _Frames.NONE:
        axes = []
        mz = zz = 0.0
    elif kind == _Frames.AXIAL:
        axes = [first + a]
    elif kind == _Frames.ZX:
        axes = [first + a, first + b]
    elif kind == _Frames.BISECT:
        axes = [-(first + a), -(first + b)]
    else:
        keyword += "-mnx-" + _GRAPH_AXES[kind]
        axes = [first + a, first + b]
        if kind != _Frames.LINE:
            axes.append(first + c)
        if kind in (_Frames.NORMAL, _Frames.LINE):
            mz = 0.0
    if kind != _Frames.ZX:
        mx = xz = 0.0
    if kind not in (_Frames.ZX, _Frames.BISECT, _Frames.PAIR):
        delta = 0.0
    theta = [[-zz / 3 + delta, 0.0, xz], [0.0, -zz / 3 - delta, 0.0], [xz, 0.0, 2 * zz / 3]]
    return mp.io.lammps.TinkerMultipole(
        first + i, axes, row["q"][i], [mx, 0.0, mz], theta, keyword=keyword
    )


def _parameters(molecules):
    prm = mp.io.lammps.TinkerPrm("MOLNEX-RIGID", _SETTINGS)
    first = 1
    for mol in molecules:
        for i, near in enumerate(mol.neighbors):
            z = mol.row["z"][i]
            prm.add_site(
                _moment(mol.row, i, first),
                z,
                _MASS[z],
                len(near),
                description=f"Site {first + i}",
                polarizability=0.0,
                thole=0.0,
                group=[first + j for j in near],
                vdw=(1.0, 0.0),
            )
        first += len(mol.neighbors)
    raw = bytearray()
    prm.write(raw)
    return raw.decode("ascii")


def _data(molecules, xyz, owners, multipoles, on):
    """One native type per site, with local template indices shifted exactly once."""
    ids = np.arange(1, len(xyz) + 1, dtype=np.uint64)
    atoms = dict(
        id=ids,
        mol_id=owners,
        type_id=ids,
        charge=np.zeros(len(ids))
        if multipoles
        else np.concatenate([m.row["q"] for m in molecules], dtype=np.float64),
        mass=np.asarray([_MASS[z] for m in molecules for z in m.row["z"]]),
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
    )
    if multipoles:
        atoms[str(mp.core.keys.TINKER_TYPE)] = ids
    edges = []
    extra = np.empty((len(ids), 39)) if on else None
    start = 0
    for mol in molecules:
        edges.append(np.asarray(mol.row["bonds"], dtype=np.uint64) + start)
        stop = start + len(mol.row["z"])
        if extra is not None:
            extra[start:stop] = mol.deformation
            neighbors = extra[start:stop, 12:18]
            neighbors[neighbors > 0] += start
        start = stop
    if extra is not None:
        extra[:, 1] = ids
        extra[:, 2] = owners
        fields = [name for names in _SECTIONS.values() for name in names]
        atoms.update(zip(fields, extra.T, strict=True))
    a, b = np.concatenate(edges).T
    bonds = dict(atomi=a, atomj=b, type_id=np.ones(len(a), dtype=np.uint64))
    box = mp.Box.bounding(xyz, padding=[20.0] * 3, pbc=[False] * 3)
    frame = mp.Frame(blocks={"atoms": atoms, "bonds": bonds}, box=box)
    raw = bytearray()
    mp.io.write_lammps_data(
        raw,
        frame,
        atom_style="amoeba" if multipoles else "full",
        units="real",
        atom_sections=_SECTIONS if on else None,
    )
    if on:
        require(max(map(len, raw.splitlines())) < 254, "LAMMPS data section too wide")
    return raw.decode("ascii")


def _program(multipoles, on):
    """Only intermolecular Coulomb or permanent AMOEBA terms are enabled."""
    style = "amoeba" if multipoles else "full"
    lines = [
        "units real",
        "boundary f f f",
        f"atom_style {style}",
        "bond_style zero",
        "dihedral_style none",
    ]
    reader = "read_data system.data"
    if multipoles:
        lines += [
            "fix kind all property/atom i_amtype ghost yes",
            "fix classification all property/atom i_amgroup d_redID d_pval ghost yes",
            "fix orientation all property/atom i_polaxe d2_xyzaxis 3",
        ]
        reader += ' fix kind NULL "Tinker Types"'
        if on:
            for i, (section, fields) in enumerate(_SECTIONS.items()):
                lines.append(f"fix mnx{i} all property/atom d2_mnx_{section[3:]} {len(fields)}")
                reader += f' fix mnx{i} NULL "{section}"'
    lines += [reader, "bond_coeff *"]
    if multipoles:
        pair = "mpole/mnx129" if on else "mpole/rspace"
        lines += [
            f"pair_style amoeba include {pair} bond dihedral",
            "pair_coeff * * system.prm system.key",
            "special_bonds lj/coul 0.5 0.5 0.5 one/five yes",
        ]
    else:
        lines += ["pair_style coul/cut 24.0", "pair_coeff * *", "special_bonds lj/coul 0 0 0"]
    lines += [
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes exclude molecule/intra all",
    ]
    if multipoles:
        lines.append("compute parts all pair amoeba")
    fields = " c_parts[4] c_parts[5]" if multipoles else ""
    lines += [
        "timestep 0.1",
        "fix evaluate all nve",
        "thermo 1",
        "thermo_style custom step pe ecoul evdwl emol ke etotal" + fields,
        "thermo_modify norm no lost error format float %.17g",
        "dump audit all custom 1 frames.dump id x y z fx fy fz",
        "dump_modify audit sort id format float %.17g",
        "run 0",
        "unfix evaluate",
    ]
    return "\n".join(lines) + "\n"


def render(book: dict, request: dict, *, on: bool = False, graphs=None) -> dict[str, str]:
    """Bind a validated book to coordinates, optionally reusing its validated graphs."""
    meta = book["meta"]
    mode = Mode(meta["variant"], meta["rank"], meta["motion"])
    require(type(on) is bool and (not on or mode.responsive), "No active motion coefficients")
    molecules, xyz, owners = _bind(book, request, mode, on, graphs)
    multipoles = mode.rank > 0
    files = {
        "system.in": _program(multipoles, on),
        "system.data": _data(molecules, xyz, owners, multipoles, on),
    }
    if multipoles:
        files["system.prm"] = _parameters(molecules)
        files["system.key"] = "cutoff 24\ntaper 22\n"
    return files
