"""Optional graph-only response table. No runtime weights or geometry-specific coefficients."""

from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import molpy as mp
import numpy as np

from deformation import basis, response, shape, trial
from field_response.common import digest, require, save
from native_tables import frames
from permanent_export import coordinates, tables, topology
from three_axis import export

FORMAT = "mnx-deformation-129"
UNITS = dict(
    stretch="e",
    bend="e angstrom",
    tilt="e angstrom",
    plane="e angstrom",
    third="angstrom^3",
    remote="angstrom^3",
    offset="e angstrom",
    length="angstrom",
    cosine="1",
)
ARMS = ("all", "local")
HEADER = "9cd90a2f54242a3748170d86a3faf07c5e01eedbc0e8147657cda1cfd2c4b54b"
CHANNELS = tuple(basis.SCALES)
NCOL = 39
GROUPS = (("deform", 0, 12), ("bonds", 12, 24), ("cosA", 24, 32), ("cosB", 32, 39))
SECTIONS = {
    "MNX" + name: [f"mnx_{name}_{i}" for i in range(stop - start)]
    for name, start, stop in GROUPS
}


def compatible(top):
    require(
        top.rank in (1, 2)
        and not top.enabled
        and not top.flags["polarization"]
        and not top.flags["penetration"]
        and top.flags["short_range"] == "off",
        "Standalone dipole or quadrupole only",
    )


def serialize(t):
    return dict(sites=t.sites.tolist(), lengths=t.lengths.tolist(), cosines=t.cosines.tolist())


def parse(row, packed, arm):
    n = len(row["z"])
    require(
        type(packed) is dict and set(packed) == {"sites", "lengths", "cosines"} and arm in ARMS,
        "Unknown response",
    )
    bonds = np.asarray(row["bonds"], dtype=np.int64)
    e, t, r, s = shape.paths(SimpleNamespace(z=row["z"], bonds=bonds))
    site = tables.numbers(packed["sites"], (n, 7)).astype(float)
    length = tables.numbers(packed["lengths"], (len(bonds),)).astype(float)
    cos = tables.numbers(packed["cosines"], (len(e),)).astype(float)
    require(
        (abs(site) <= 100).all()
        and (length >= 0.8).all()
        and (length <= 2.85).all()
        and (cos >= -1).all()
        and (cos <= 0.7).all(),
        "Invalid response parameters",
    )
    for col, k in enumerate(CHANNELS):
        if k not in trial.ARMS[arm]:
            require(not np.any(site[:, col]), "Disabled interaction present")
    return response.Table(np.array(row["q"]), site, bonds, length, e, cos, t, s, r)


def verify(top, data, extra, stamp):
    compatible(top)
    metadata = dict(
        schema=FORMAT,
        units=UNITS,
        columns=list(CHANNELS),
        shape=basis.SHAPE,
        trial=response.COEFFICIENTS,
        header=HEADER,
        permanent=stamp,
        network_calls_per_step=0,
        production=False,
    )
    require(
        type(extra) is dict
        and set(extra) == set(metadata) | {"tables", "arm"}
        and all(extra[k] == v for k, v in metadata.items())
        and set(extra["tables"]) == set(data["tables"]),
        "Response or parent mismatch",
    )
    out = {}
    for key, row in data["tables"].items():
        table = parse(row, extra["tables"][key], extra["arm"])
        ids = top.templates[key].graph["equivalent"].numpy()
        for k in np.unique(ids):
            require(
                np.ptp(table.sites[ids == k], axis=0).max() < 1e-9, "Different equivalent sites"
            )
        out[key] = table
    return out


def write(dest, top, data, arm, records):
    compatible(top)
    require(arm in ARMS, "Choose all or local")
    stamp = tables.write(dest, top, data)
    extra = dict(
        schema=FORMAT,
        units=UNITS,
        columns=list(CHANNELS),
        shape=basis.SHAPE,
        trial=response.COEFFICIENTS,
        header=HEADER,
        permanent=stamp,
        network_calls_per_step=0,
        production=False,
        tables={k: serialize(v) for k, v in records.items()},
        arm=arm,
    )
    verify(top, data, extra, stamp)
    name = "response.json"
    token = save(dest / name, extra)
    (dest / "response.sha256").write_text(f"{token}  {name}\n")
    return token


def read(folder):
    top, data, stamp = tables.read(folder)
    path = folder / "response.json"
    token = digest(path)
    require(
        (folder / "response.sha256").read_text() == token + "  response.json\n",
        "Response has changed",
    )
    extra = topology.load(path)
    return top, data, verify(top, data, extra, stamp), token


def block(table, molecule, first):
    """Use one-based LAMMPS tags, sorted neighbors, then lexicographic cosines."""
    n = len(table.charges)
    out = np.zeros((n, NCOL))
    out[:, 0] = 129
    out[:, 1] = first + np.arange(n)
    out[:, 2] = molecule
    out[:, 4] = table.charges
    out[:, 5:12] = table.sites
    near = [{} for _ in range(n)]
    for (i, j), r in zip(table.bonds, table.lengths, strict=True):
        require(i != j and j not in near[i], "Bad bond")
        near[i][j] = near[j][i] = r
    cos = {tuple(t): v for t, v in zip(table.angles, table.cosines, strict=True)}
    for i, d in enumerate(near):
        order = sorted(d)
        size = len(order)
        require(1 <= size <= 6, "Unsupported valence")
        out[i, 3] = size
        out[i, 12 : 12 + size] = np.asarray(order) + first
        out[i, 18 : 18 + size] = [d[j] for j in order]
        for j, (a, b) in enumerate(combinations(order, 2)):
            out[i, 24 + j] = cos.pop((i, a, b))
    require(not cos and np.isfinite(out).all(), "Graph angle count")
    return out


def inject(files, rows, responses):
    tables = []
    first = 1
    for molecule, (row, params) in enumerate(zip(rows, responses, strict=True), 1):
        require(
            np.array_equal(row["bonds"], params.bonds)
            and np.array_equal(row["q"], params.charges),
            "Wrong component",
        )
        tables.append(block(params, molecule, first))
        first += len(row["z"])
    payload = np.concatenate(tables)
    require(payload.shape[1] == NCOL, "Column count")
    cmd = 'read_data system.data fix kind NULL "Tinker Types"'
    style = "pair_style amoeba include mpole/rspace bond dihedral"
    script = files["system.in"]
    require(
        script.count(cmd) == 1
        and script.count(style) == 1
        and "exclude molecule/intra all" in script
        and "boundary f f f" in script
        and "polar/" not in script,
        "Not the isolated permanent deck",
    )
    # LAMMPS read_data uses 256-byte lines. Split without rounding coefficients.
    frame = mp.io.read_lammps_data(files["system.data"].encode(), atom_style="amoeba")
    atoms = frame["atoms"]
    require(
        frames.TINKER in atoms
        and np.array_equal(atoms["id"], payload[:, 1])
        and np.array_equal(atoms["mol_id"], payload[:, 2]),
        "Unexpected response site identities",
    )
    fix = ""
    reader = cmd
    for k, (name, start, stop) in enumerate(GROUPS):
        section = "MNX" + name
        fix += f"fix mnx{k} all property/atom d2_mnx_{name} {stop - start}\n"
        reader += f' fix mnx{k} NULL "{section}"'
        fields = SECTIONS[section]
        for field, values in zip(fields, payload[:, start:stop].T, strict=True):
            atoms[field] = values
    data = frames.encode(frame, amoeba=True, atom_sections=SECTIONS).decode()
    require(max(map(len, data.splitlines())) < 254, "LAMMPS data section too wide")
    script = script.replace(cmd, fix + reader)
    script = script.replace(style, style.replace("mpole/rspace", "mpole/mnx129"))
    return {**files, "system.in": script, "system.data": data}


def render(folder, request, *, on):
    require(type(on) is bool, "Expected boolean switch")
    if on:
        top, data, updates, _ = read(folder)
    else:
        top, data, _ = tables.read(folder)
    ids, xyz = coordinates.bind(top, request)
    rows = [data["tables"][t["graph"]] for t in ids]
    files = export.native(top, rows, xyz, "graph")
    return inject(files, rows, [updates[t["graph"]] for t in ids]) if on else files
