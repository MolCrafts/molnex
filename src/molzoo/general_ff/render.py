"""Validate static topology once and bind each configuration to a MolPy frame.

Tables, poses and LAMMPS input strings are independent of the model runtime.
Only geometry checks and native input generation need MolPy and NumPy.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

from .validation import ELEMENTS, decode, encode, require
from .validation import load as load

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


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def line(*fields):
    return " ".join(format(v, ".17g") if type(v) is float else str(v) for v in fields)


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
    return decode(data)


class Geometry:
    """Immutable-in-use map, graph and bonded constraints for one template."""

    def __init__(self, row):
        import molpy as mp
        import numpy as np

        from .chemistry import domain, mapped_mol, numbers

        self.z = tuple(row["z"])
        n = len(self.z)
        require(2 <= n <= 80, "Atom count")
        require(all(type(k) is int and k in ELEMENTS for k in self.z), "Unknown template element")
        # Use exactly the compiler's aromaticity and stereo conventions.
        self._graph = mapped_mol(row["smiles"])
        require(domain(self._graph) is None, "Outside the neutral explicit-H domain")
        require(
            tuple(numbers(self._graph)) == self.z, "Template elements disagree with mapped SMILES"
        )
        self._space = mp.Box(mp.core.Cell.undefined())
        self._top = self._graph.topology()
        self._radii = tuple(row["covalent_A"])
        require(
            len(self._radii) == n and all(finite(r) and r > 0 for r in self._radii),
            "Unknown covalent radii",
        )
        bonded = {tuple(sorted(path)) for path, _ in row["bond"]}
        require(
            bonded == {tuple(sorted(pair)) for pair in (self._top.bonds() + 1).tolist()},
            "Template bonds disagree with mapped SMILES",
        )
        self._triples = [(i - 1, j - 1, k - 1) for (i, j, k), _ in row["angle"]]
        self._linear = np.array(
            [abs(theta - 180) < 1e-8 for _, (_, theta) in row["angle"]], dtype=bool
        )

    def map_atoms(self, item):
        """Bind coordinates in arbitrary input order to the one-based template map."""
        from .chemistry import ordered_coordinates

        require(set(item) == {"template", "atoms"}, "Expected template and atoms")
        return ordered_coordinates(item["atoms"], self.z)

    def validate(self, xyz):
        """Check map-ordered coordinates of one or multiple conformations."""
        import numpy as np

        from .chemistry import validate_covalent

        validate_covalent(
            self._graph, xyz, space=self._space, topology=self._top, radii=self._radii
        )
        if self._triples:
            sine, cosine = self._space.bond_angle_components(xyz, self._triples)
            valid = (sine > 0.04) | ((cosine < 0) & self._linear)
            if not valid.all():
                index = int(np.argmin(valid)) % len(self._triples)
                i, j, k = self._triples[index]
                raise ValueError(f"Singular angle {i + 1}-{j + 1}-{k + 1}")

    def coordinates(self, item):
        coords = self.map_atoms(item)
        self.validate(coords)
        return coords


def geometry(row, item):
    return Geometry(row).coordinates(item).tolist()


def paths(row, n, styles, *, geometry=None):
    """Check one-based table entries against MolPy's zero-based topology."""
    import molpy as mp

    nb, nt, _, _ = styles
    top = mp.Topology(n) if geometry is None else geometry._top
    bonds = []
    expected = {}
    if geometry is not None:
        from .chemistry import torsion_paths

        hybrid = mp.perceive.perceive_hybridizations(geometry._graph)
        proper, centers = torsion_paths(top, hybrid)
        expected["proper"] = {min(tuple(p), tuple(p[::-1])) for p in proper}
        expected["improper"] = {(j, k) for j, *adj in centers for k in adj}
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
                bonds.append(ids)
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
            if geometry is None:
                top.add_bonds(bonds)
            require(top.n_components == 1, "Disconnected graph")
            near = int(top.nonbonded_pairs()[1].sum())
            require(type(row["one_four"]) is int and near == row["one_four"], "Missing 1-4 terms")
        elif kind == "angle":
            require(len(seen) == top.n_angles, "Missing graph terms")
        elif kind in expected:
            require(seen == expected[kind], "Incorrect or missing " + kind + " terms")
        elif kind == "improper":
            for j, _ in seen:
                require(all((j, k) in seen for k in top.neighbors(j)), "Incomplete improper")


def system(types, blocks, coords, styles, cutoff, box):
    """Build the force field and matching typed frame in the same registration order."""
    import molpy as mp
    from molpy.ff import forcefield as ff

    bond, proper, mix, coul = styles
    field = ff.ForceField("molnex", units="real")
    field.set_special_bonds([0.0, 0.0, 0.5], [0.0, 0.0, coul])
    kind = field.def_style("atom", "full")
    lj = field.def_style("pair", "lj/cut", dict(cutoff=cutoff, mixing=mix))
    if not isinstance(kind, ff.AtomStyle) or not isinstance(lj, ff.PairStyle):
        raise TypeError("Expected MolPy atom and pair styles")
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
        if not isinstance(
            bonded, (ff.BondStyle, ff.AngleStyle, ff.DihedralStyle, ff.ImproperStyle)
        ):
            raise TypeError("Expected a MolPy bonded style")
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


@dataclass(frozen=True, slots=True)
class _Template:
    geometry: Geometry
    mass: tuple
    charge: tuple
    sigma: tuple
    epsilon: tuple
    terms: tuple

    @classmethod
    def from_row(cls, row, styles):
        n = len(row["z"])
        require(2 <= n <= 80, "Atom count")
        mass, charge, sigma, epsilon = (
            tuple(row[k]) for k in ("mass", "charge_e", "sigma_A", "epsilon_kcal")
        )
        require(len(mass) == len(charge) == len(sigma) == len(epsilon) == n, "Incomplete atoms")
        require(
            all(map(finite, charge)) and abs(math.fsum(charge)) < 1e-9,
            "Nonneutral template",
        )
        require(
            all(finite(m) and m > 0 for m in mass)
            and all(abs(q) < 3 for q in charge)
            and all(finite(s) and 0.5 < s < 4.8 for s in sigma)
            and all(finite(e) and 0 < e < 1.5 for e in epsilon),
            "Unphysical parameters",
        )
        geometry = Geometry(row)
        terms = tuple((k, ids, tuple(v)) for k, ids, v in paths(row, n, styles, geometry=geometry))
        return cls(geometry, mass, charge, sigma, epsilon, terms)


def _blocks(molecules):
    """Register atom and term types in first-occurrence order, once per template."""
    types = {k: {} for k in ("atom", *(g[0] for g in GROUPS))}
    blocks = {k: [] for k in types}
    registrations = {}

    def register(kind, value):
        items = types[kind]
        return items.setdefault(value, f"{kind}{len(items) + 1}")

    for index, mol in enumerate(molecules, 1):
        key = id(mol)
        if key not in registrations:
            labels = [
                register("atom", params)
                for params in zip(mol.mass, mol.epsilon, mol.sigma, strict=True)
            ]
            terms = []
            for kind, ids, coeff in mol.terms:
                ends = tuple(labels[i] for i in ids)
                terms.append((kind, register(kind, (ends, coeff)), ids))
            registrations[key] = tuple(zip(labels, mol.charge, strict=True)), terms
        atoms, terms = registrations[key]
        offset = len(blocks["atom"])
        blocks["atom"].extend((index, label, q) for label, q in atoms)
        for kind, tag, ids in terms:
            blocks[kind].append((tag, *(i + offset for i in ids)))
    return types, blocks


def _check_overlap(points, box):
    """Reject coincident sites without allocating cells over empty vacuum."""
    cutoff = math.nextafter(0.25, math.inf)
    if hasattr(box, "has_close_pair"):
        require(not box.has_close_pair(points, cutoff), "Overlapping atoms")
    else:
        _check_overlap_legacy(points, box, cutoff)


def _check_overlap_legacy(points, box, cutoff):
    """Bound the MolPy work per call on older runtimes without has_close_pair."""
    import molpy as mp
    import numpy as np

    search = mp.core.NeighborList(cutoff, brute_force=True)
    width = 16
    if len(points) <= 2 * width:
        search.build(points, box)
        require(not search.neighbors(dist_sq=False, disp=False).n_pairs, "Overlapping atoms")
        return
    # Extend each slab by the cutoff along the largest Cartesian extent.
    # Outward rounding retains pairs that straddle a boundary by one ulp.
    axis = int(np.argmax(np.ptp(points, axis=0)))
    ordered = points[points[:, axis].argsort()]
    x = ordered[:, axis]
    starts = np.arange(0, len(points), width)
    last = np.minimum(starts + width, len(points)) - 1
    limits = np.nextafter(x[last] + math.nextafter(cutoff, math.inf), math.inf)
    stops = np.searchsorted(x, limits, side="right")
    for start, stop in zip(starts, stops, strict=True):
        end = min(start + 2 * width, stop)
        search.build(ordered[start:end], box)
        require(not search.neighbors(dist_sq=False, disp=False).n_pairs, "Overlapping atoms")
        # A plane of equal projections can span many slabs. Never allocate
        # its full pair matrix or ask a cell list to index the cluster box.
        for left in range(end, stop, 128):
            r = box.pairwise_distances(
                ordered[start : start + width], ordered[left : min(left + 128, stop)]
            )
            require(r.min() > cutoff, "Overlapping atoms")


class PreparedTable:
    """Reusable snapshot of a table, without retaining input dictionaries or coordinates.

    Every call verifies the *current* instance list, atom maps, stereochemistry,
    covalent distances, angles and cross-instance overlaps. The stored topology
    and parameter tuples cannot drift if callers later modify their input table.
    """

    def __init__(self, table):
        require(
            table["schema"] == "molnex.classical.1" and table["profile"] in CONVENTIONS,
            "Unsupported table",
        )
        self._profile = table["profile"]
        self._styles = CONVENTIONS[self.profile]
        _, _, mix, coul = self._styles
        require(
            table["units"] == ["kcal/mol", "angstrom", "e", "degree"]
            and table["scale14"] == [0.5, coul]
            and table["mix_sigma"] == mix
            and table["mix_epsilon"] == "geometric",
            "Unexpected conventions",
        )
        require(isinstance(table["templates"], dict) and table["templates"], "Missing templates")
        self._templates = {
            name: _Template.from_row(row, self._styles) for name, row in table["templates"].items()
        }

    @property
    def profile(self):
        return self._profile

    def bind(self, poses, *, native_box=True):
        """Validate coordinates in batches by template, preserving the input instance order."""
        import molpy as mp
        import numpy as np

        require(
            set(poses) in ({"instances"}, {"instances", "steps"})
            and poses["instances"]
            and poses.get("steps", 0) == 0,
            "Expected static coordinates",
        )
        molecules, arrays = [], []
        batches = {}
        for item in poses["instances"]:
            name = item["template"]
            require(name in self._templates, "Missing template")
            mol = self._templates[name]
            molecules.append(mol)
            xyz = mol.geometry.map_atoms(item)
            arrays.append(xyz)
            batches.setdefault(name, []).append(xyz)
        for name, frames in batches.items():
            geometry = self._templates[name].geometry
            geometry.validate(frames[0] if len(frames) == 1 else np.stack(frames))
        points = np.concatenate(arrays, axis=0)
        box = (
            mp.Box.bounding(points, padding=[8.0] * 3, pbc=[False] * 3)
            if native_box
            else mp.Box(mp.core.Cell.undefined())
        )
        _check_overlap(points, box)
        return molecules, points, box

    def render(self, poses, *, steps=0, forces=False):
        require(type(steps) is int and 0 <= steps <= 4096, "Invalid check length")
        molecules, points, box = self.bind(poses)
        types, blocks = _blocks(molecules)
        return _deck(types, blocks, points, self._styles, box, steps, forces)


def render(table, poses, *, steps=0, forces=False):
    return PreparedTable(table).render(poses, steps=steps, forces=forces)


def _deck(types, blocks, points, styles, box, steps, forces):
    import molpy as mp
    import numpy as np

    diagonal = float(mp.op.vector_lengths(np.ptp(points, axis=0)))
    cutoff = float(math.ceil(diagonal) + 5)
    frame, field = system(types, blocks, points, styles, cutoff, box)
    one = max(2000, len(points) + 1)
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
