"""Bind coordinate rows by map number, not by row order, before any native export."""

from __future__ import annotations

import molpy as mp
import numpy as np

import axes
import chemistry
from field_response.common import require
from native_release.finite import check_distances

MIN_BOND = 0.65
MAX_BOND = 1.30
MIN_CONTACT = 1.10


def violations(z, edges, x):
    """Check a single connected template on one structure or across frames."""
    z = np.asarray(z)
    edges = np.asarray(edges)
    n = len(z)
    require(
        z.ndim == 1 and z.dtype.kind in "iu" and n >= 2 and np.all((z >= 1) & (z <= 118)),
        "Invalid elements",
    )
    require(
        edges.ndim == 2
        and edges.shape[1] == 2
        and edges.dtype.kind in "iu"
        and len(edges) >= n - 1
        and edges.min() >= 0
        and edges.max() < n,
        "Invalid connectivity",
    )
    top = mp.Topology(n)
    top.add_bonds(edges.tolist())
    require(
        top.n_bonds == len(edges) and np.all(edges[:, 0] != edges[:, 1]),
        "Repeated or diagonal edge",
    )
    require(top.n_components == 1, "Disconnected molecular template")
    atoms = mp.Atomistic.from_frame(mp.Frame({"atoms": {"atomic_number": z}}))
    return mp.Box(mp.core.Cell.undefined()).covalent_violations(
        np.asarray(x, dtype=float),
        top,
        atoms.covalent_radii(),
        bond_ratio=(MIN_BOND, MAX_BOND),
        min_contact_ratio=MIN_CONTACT,
        bond_length=(0.55, 2.8),
    )


def inspect(z, edges, x):
    """Report problems in the original problem, then one-based map order."""
    xyz = np.asarray(x, dtype=float)
    require(xyz.shape == (len(z), 3), "Wrong geometry")
    findings = violations(z, edges, xyz)
    problems = {
        "short_bond": "short bond",
        "long_bond": "long bond",
        "short_contact": "short nonbonded contact",
    }
    return [
        dict(
            problem=reason,
            maps=[k + 1 for k in v.pair],
            elements=[int(z[k]) for k in v.pair],
            distance_A=v.distance,
            ratio=v.ratio,
        )
        for kind, reason in problems.items()
        for v in findings
        if v.kind == kind
    ]


def validate_axes(recipe, x):
    if not recipe:
        return
    code = np.asarray(recipe)
    _, mask = mp.ff.charge.MultipoleFrames(code).basis(x)
    kind = code[:, 0]
    live = kind != axes.NONE
    across = (kind == axes.PAIR) | (kind == axes.BISECT) | (kind == axes.ZX)
    require(
        np.array_equal(mask[:, 2], live) and np.array_equal(mask[:, 3], across),
        "Singular local axis. Do not discard a moment.",
    )


def molecule(template, atoms, label):
    z = template.graph["z"].tolist()
    require(
        type(atoms) is list and len(atoms) == len(z), "Provide one mapped coordinate per atom"
    )
    for r in atoms:
        require(type(r) is list and len(r) == 5, "Expected [map, Z, x, y, z] in angstrom")
        require(type(r[0]) is int and type(r[1]) is int, "Expected integer map and element")
        require(all(type(u) in (float, int) for u in r[2:]), "Invalid position")
    order = [r[0] for r in atoms]
    x = mp.core.AtomMap(order).coordinates(
        [r[1] for r in atoms], np.asarray([r[2:] for r in atoms], dtype=np.float64), z
    )
    mp.perceive.validate_stereo(chemistry.mapped_mol(template.smiles), x)
    flags = inspect(z, template.graph["pairs"].tolist(), x)
    if flags:
        raise ValueError(
            f"{label} geometry conflicts with connectivity. Verify the mapped input. {flags[:4]}"
        )
    validate_axes(template.recipe, x)
    return x, order


def bind(top, request):
    require(
        type(request) is dict
        and set(request) == {"steps", "instances"}
        and type(request["steps"]) is int
        and request["steps"] == 0,
        "Use nonperiodic single points with steps=0",
    )
    rows = request["instances"]
    require(
        type(rows) is list and len(rows) >= 2, "At least two separate molecules are required"
    )
    ids = []
    instances = []
    positions = []
    offset = 0
    for j, r in enumerate(rows, 1):
        require(
            type(r) is dict
            and set(r) == {"template", "atoms"}
            and type(r["template"]) is str
            and r["template"] in top.refs,
            "Invalid template reference",
        )
        name = r["template"]
        token = top.refs[name]
        x, order = molecule(top.templates[token], r["atoms"], f"Instance {j} ({name})")
        positions.append(x)
        ids.extend([j] * len(x))
        instances.append(
            dict(
                molecule=j,
                template=name,
                graph=token,
                input_row_to_lammps_id=[offset + i for i in order],
                map_to_lammps_id=list(range(offset + 1, offset + 1 + len(x))),
            )
        )
        offset += len(x)
    coords = np.concatenate(positions)
    check_distances(coords, 22.0)
    labels = np.asarray(ids)
    space = mp.Box(mp.core.Cell.undefined())
    for start in range(0, len(coords), 128):
        stop = min(start + 128, len(coords))
        distances = space.pairwise_distances(coords[start:stop], coords[:stop])
        other = labels[start:stop, None] != labels[None, :stop]
        require(
            np.all(distances[other] > 1.8), "Intermolecular separation must exceed 1.8 angstrom"
        )
    return instances, positions
