"""Validate a fixed classical table and build its LAMMPS input with MolPy.

File verification stays independent of the optional model compiler. Import
MolPy only for tasks that use a graph, positions or force-field parameters.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

CONVENTIONS = {
    "internal": ("morse", "harmonic", "arithmetic", 2 / 3),
    "gaff2": ("harmonic", "harmonic", "arithmetic", 1 / 1.2),
    "opls-aa": ("harmonic", "opls", "geometric", 0.5),
}
GROUPS = (
    ("bond", "Bonds", 2),
    ("angle", "Angles", 3),
    ("proper", "Dihedrals", 4),
    ("improper", "Impropers", 4),
)
ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def line(*fields):
    return " ".join(format(v, ".17g") if type(v) is float else str(v) for v in fields)


def load(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate JSON key")
    return obj


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def save_table(path, data):
    raw = encode(data)
    stamp = hashlib.sha256(raw).hexdigest()
    path = Path(path)
    path.mkdir(parents=True)
    (path / "table.json").write_bytes(raw)
    (path / "SHA256SUMS").write_text(stamp + "  table.json\n")
    return stamp


def read_table(path):
    path = Path(path)
    data = (path / "table.json").read_bytes()
    stamp = hashlib.sha256(data).hexdigest()
    require((path / "SHA256SUMS").read_text() == stamp + "  table.json\n", "Edited table")
    return json.loads(data, object_pairs_hook=unique)


def geometry(row, item):
    import molpy as mp
    import numpy as np

    z = row["z"]
    n = len(z)
    require(
        set(item) == {"template", "atoms"} and len(item["atoms"]) == n and 2 <= n <= 80,
        "Atom count",
    )
    atoms = item["atoms"]
    require(
        all(
            len(r) == 5 and type(r[0]) is int and type(r[1]) is int and all(map(finite, r[2:]))
            for r in atoms
        ),
        "Use [map,Z,x,y,z]",
    )
    require(all(type(k) is int and k in ELEMENTS for k in z), "Unknown template element")
    mapping = mp.core.AtomMap([a[0] for a in atoms])
    coords = mapping.coordinates(
        [a[1] for a in atoms], np.asarray([a[2:] for a in atoms], dtype=np.float64), z
    )
    graph = mp.io.smiles.read_smiles(row["smiles"]).to_atomistic()
    # Match chemistry.standardize even when rendering without the compiler.
    # Delocalized bonds no longer carry the input Kekule form's E/Z labels.
    mp.perceive.assign_aromaticity(graph, reperceive=True)
    graph = mp.core.AtomMap.from_molecule(graph).reorder(graph)
    require(
        [a["atomic_number"] for a in graph.atoms] == z,
        "Template elements disagree with mapped SMILES",
    )
    mp.perceive.validate_stereo(graph, coords)
    space = mp.Box(mp.core.Cell.undefined())
    top = graph.topology()
    radii = row["covalent_A"]
    require(len(radii) == n and all(finite(r) and r > 0 for r in radii), "Unknown covalent radii")
    bonded = {tuple(sorted(path)) for path, _ in row["bond"]}
    require(
        bonded == {tuple(sorted(pair)) for pair in (top.bonds() + 1).tolist()},
        "Template bonds disagree with mapped SMILES",
    )
    findings = space.covalent_violations(
        coords,
        top,
        radii,
        bond_ratio=(0.65, 1.30),
        min_contact_ratio=1.10,
        bond_length=(0.55, 2.8),
    )
    if findings:
        first = findings[0]
        i, j = first.pair
        if first.kind == "short_contact":
            raise ValueError(f"Nonbonded clash at {i + 1}-{j + 1}")
        raise ValueError(f"Check bond {i + 1}-{j + 1} and angstrom units")
    triples = [[i - 1, j - 1, k - 1] for (i, j, k), _ in row["angle"]]
    sine, cosine = space.bond_angle_components(coords, triples)
    for ((i, j, k), (_, theta)), s, c in zip(row["angle"], sine, cosine, strict=True):
        require(
            s > 0.04 or (c < 0 and abs(theta - 180) < 1e-8),
            f"Singular angle {i}-{j}-{k}",
        )
    return coords.tolist()


def paths(row, n, styles):
    """Check one-based table entries against MolPy's zero-based topology."""
    import molpy as mp

    nb, nt, _, _ = styles
    top = mp.Topology(n)
    counts = [3 if nb == "morse" else 2, 2, 4 if nt == "opls" else 6, 1]
    for (kind, _, arity), width in zip(GROUPS, counts, strict=True):
        seen = set()
        for path, v in row[kind]:
            require(
                len(path) == arity == len(set(path))
                and all(type(i) is int and 1 <= i <= n for i in path),
                "Invalid connectivity",
            )
            require(len(v) == width and all(map(finite, v)), "Bad coefficients")
            ids = tuple(i - 1 for i in path)
            # An improper is centered at atom 2. Interchanging the two end
            # atoms leaves its cosine unchanged, but the three axes differ.
            key = (ids[1], ids[2]) if kind == "improper" else min(ids, ids[::-1])
            require(key not in seen, "Duplicate " + kind)
            seen.add(key)
            if kind == "bond":
                require(min(v) > 0, "Invalid bond")
                top.add_bonds([ids])
                yield kind, ids, v
            elif kind == "improper":
                i, j, k, l = ids
                require(v[0] >= 0 and set(top.neighbors(j)) == {i, k, l}, "Invalid improper")
                yield kind, ids, [v[0], -1, 2]
            else:
                require(
                    all(top.are_bonded(i, j) for i, j in zip(ids, ids[1:], strict=False)),
                    "Invalid " + kind,
                )
                if kind == "angle":
                    require(v[0] > 0 and 0 < v[1] <= 180.00000001, "Invalid angle")
                    yield kind, ids, v
                elif nt == "opls":
                    yield kind, ids, [2 * u * (-1) ** i for i, u in enumerate(v)]
                else:
                    for order, u in enumerate(v, 1):
                        yield kind, ids, [abs(u), 1 if u >= 0 else -1, order]
        if kind == "bond":
            require(top.n_components == 1, "Disconnected graph")
            near = sum(d == 3 for d in top.pairs_block()["n_bonds"].tolist())
            require(type(row["one_four"]) is int and near == row["one_four"], "Missing 1-4 terms")
        elif kind == "angle":
            require(len(seen) == top.n_angles, "Missing graph terms")
        elif kind == "improper":
            for j, _ in seen:
                require(all((j, k) in seen for k in top.neighbors(j)), "Incomplete improper")


def system(types, blocks, coords, styles, cutoff, box):
    """Build the force field and matching typed frame in the same registration order."""
    import molpy as mp

    bond, proper, mix, coul = styles
    field = mp.ff.forcefield.ForceField("molnex", units="real")
    field.set_special_bonds([0.0, 0.0, 0.5], [0.0, 0.0, coul])
    kind = field.def_style("atom", "full")
    lj = field.def_style("pair", "lj/cut", dict(cutoff=cutoff, mixing=mix))
    field.def_style(
        "pair",
        "coul/cut",
        dict(cutoff=cutoff, coulomb=mp.core.constants.COULOMB_REAL, dielectric=1.0),
    )
    atoms = {}
    for (mass, eps, sig), tag in types["atom"].items():
        atoms[tag] = kind.def_type(tag, mass=mass)
        lj.def_type(tag, atoms[tag], epsilon=eps, sigma=sig)
    mol_id, labels, charges = zip(*blocks["atom"], strict=True)
    data = dict(
        atoms=dict(
            id=list(range(1, len(coords) + 1)),
            mol_id=list(mol_id),
            type=list(labels),
            charge=list(charges),
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
        )
    )
    harmonic = ("k", "sign", "periodicity")
    styles_and_names = [
        (bond, ("d0", "alpha", "r0") if bond == "morse" else ("k", "r0")),
        ("harmonic", ("k", "theta0")),
        (proper, ("k1", "k2", "k3", "k4") if proper == "opls" else harmonic),
        ("cvff", harmonic),
    ]
    for (name, group, arity), (style, fields) in zip(GROUPS, styles_and_names, strict=True):
        if not blocks[name]:
            continue
        key = group.lower()
        bonded = field.def_style(key[:-1], style)
        for (ends, params), tag in types[name].items():
            bonded.def_type(
                tag, *(atoms[t] for t in ends), **dict(zip(fields, params, strict=True))
            )
        columns = ("type", "atomi", "atomj", "atomk", "atoml")[: arity + 1]
        data[key] = {
            col: list(values)
            for col, values in zip(columns, zip(*blocks[name], strict=True), strict=True)
        }
    frame = mp.Frame(blocks=data)
    frame.box = box
    return frame, field


def render(table, poses, *, steps=0, forces=False):
    require(
        table["schema"] == "molnex.classical.1" and table["profile"] in CONVENTIONS,
        "Unsupported table",
    )
    styles = CONVENTIONS[table["profile"]]
    import molpy as mp
    import numpy as np

    _, _, mix, coul = styles
    require(
        table["units"] == ["kcal/mol", "angstrom", "e", "degree"]
        and table["scale14"] == [0.5, coul]
        and table["mix_sigma"] == mix
        and table["mix_epsilon"] == "geometric",
        "Unexpected conventions",
    )
    require(
        set(poses) in ({"instances"}, {"instances", "steps"})
        and poses["instances"]
        and poses.get("steps", 0) == 0,
        "Expected static coordinates",
    )
    require(type(steps) is int and 0 <= steps <= 4096, "Invalid check length")
    types = {k: {} for k in ("atom", *(g[0] for g in GROUPS))}
    blocks = {k: [] for k in types}
    coords = []

    def register(kind, v):
        items = types[kind]
        return items.setdefault(v, f"{kind}{len(items) + 1}")

    for m, item in enumerate(poses["instances"], 1):
        require(item["template"] in table["templates"], "Missing template")
        row = table["templates"][item["template"]]
        n = len(row["z"])
        require(2 <= n <= 80, "Atom count")
        terms = list(paths(row, n, styles))
        x = geometry(row, item)
        offset = len(coords)
        require(
            len(row["mass"])
            == len(row["charge_e"])
            == len(row["sigma_A"])
            == len(row["epsilon_kcal"])
            == n,
            "Incomplete atoms",
        )
        require(
            all(map(finite, row["charge_e"])) and abs(math.fsum(row["charge_e"])) < 1e-9,
            "Nonneutral template",
        )
        for i, v in enumerate(x):
            mass, q, sig, eps = (row[k][i] for k in ("mass", "charge_e", "sigma_A", "epsilon_kcal"))
            require(
                all(map(finite, (mass, q, sig, eps)))
                and mass > 0
                and abs(q) < 3
                and 0.5 < sig < 4.8
                and 0 < eps < 1.5,
                "Unphysical parameters",
            )
            t = register("atom", (mass, eps, sig))
            coords.append(v)
            blocks["atom"].append((m, t, q))
        for k, ids, c in terms:
            ends = tuple(blocks["atom"][i + offset][1] for i in ids)
            t = register(k, (ends, tuple(c)))
            blocks[k].append((t, *(i + offset for i in ids)))

    points = np.ascontiguousarray(coords, dtype=np.float64)
    box = mp.Box.bounding(points, padding=[8.0] * 3, pbc=[False] * 3)
    diagonal = float(mp.op.vector_lengths(np.ptp(points, axis=0)))
    cutoff = float(math.ceil(diagonal) + 5)
    search = mp.core.NeighborList(math.nextafter(0.25, math.inf), brute_force=len(points) < 512)
    search.build(points, box)
    require(
        len(search.neighbors(disp=False, dist_sq=False).point_indices()) == 0,
        "Overlapping atoms",
    )
    frame, field = system(types, blocks, points, styles, cutoff, box)
    one = max(2000, len(coords) + 1)
    src = [
        line("neigh_modify one", one, "page", max(100000, 20 * one)),
        "fix integrator all nve",
        "timestep 0.1",
        line("thermo", 32 if steps else 1),
        "thermo_style custom step pe ebond eangle edihed eimp evdwl ecoul ke etotal temp",
        "thermo_modify norm no format float %.17g lost error",
        line("run", steps),
    ]
    if forces:
        src += [
            "write_dump all custom forces.dat id fx fy fz modify sort id "
            'format line "%d %.17g %.17g %.17g"'
        ]
    deck = mp.io.write_lammps_inputs(
        None,
        frame=frame,
        forcefield=field,
        atom_style="full",
        inline=True,
        fixed_boundary=True,
        body="\n".join(src),
    )
    return {
        "system.in": deck["input"].decode("utf-8"),
        "system.data": deck["data"].decode("utf-8"),
    }


def write(folder, files):
    folder = Path(folder)
    folder.mkdir(parents=True)
    for name, body in files.items():
        (folder / name).write_text(body)
