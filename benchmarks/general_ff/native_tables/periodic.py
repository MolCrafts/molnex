"""Render a static rigid periodic overlay in real units. No engine dependency.

The unscaled reciprocal calculation includes all sites. The overlay uses
native special-bond corrections for graphs up to three edges across. The
molecular path subtracts the central image inside its first spline.
"""

from __future__ import annotations

import itertools

import molpy as mp
import numpy as np

from cross_domain.freeze import LOCK, OUT
from native_tables import frames
from nonbonded.identity import digest, save
from nonbonded.pair_export import CUT, INNER, MASS, NATIVE, REAL, TAPER, emit_curve

TOL = {"ewald": 1e-10, "pppm": 1e-6}
FILES = ("system.data", "system.table", "system.in")


def site_types(tables, ties):
    lookup = {}
    reps = []
    mapping = {}
    for name, table in tables.items():
        ids = []
        smiles = table["smiles"]
        common = np.column_stack([table[k] for k in ("q", "core", "grid")])
        fields = np.asarray(table["abcd"])
        for site, key in enumerate(ties[smiles]):
            code = (smiles, int(key))
            if code not in lookup:
                reps.append((table, site))
                lookup[code] = len(reps)
            tid = lookup[code]
            ref, j = reps[tid - 1]
            if (
                table["z"][site] != ref["z"][j]
                or table["blocks"] != ref["blocks"]
                or table["category"][site] != ref["category"][j]
                or np.max(np.abs(common[site] - [ref[k][j] for k in ("q", "core", "grid")])) > 1e-10
                or np.max(np.abs(fields[site] - ref["abcd"][j])) > 1e-10
            ):
                raise ValueError("Cannot group inequivalent sites")
            ids.append(tid)
        mapping[name] = ids
    return reps, mapping


def pair(site, partner):
    a, i = site
    b, j = partner
    index = a["blocks"].index(b["category"][j])
    return np.array([a["q"][i], a["core"][i], a["grid"][i], *a["abcd"][i][index]], float)


def curves(folder, types):
    lines = []
    stats = {}
    with (folder / "system.table").open("w") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: periodic penetration and vdW\n")
        for i, j in itertools.combinations_with_replacement(range(len(types)), 2):
            tag = f"R{i + 1}_{j + 1}"
            a, b = types[i], types[j]
            n = emit_curve(f, tag, pair(a, b), pair(b, a), REAL)
            lines.append(f"pair_coeff {i + 1} {j + 1} table system.table {tag}")
            stats[tag] = n
    return lines, stats


def frame(items, tables, ids, box, folder, *, amoeba=False):
    offset = 0
    instances = []
    coords = []
    molecules = []
    charges = []
    masses = []
    bonds = []
    typ = []
    tinker = []
    with (folder / "charges.tsv").open("w") as f:
        f.write("id\tmolecule\ttemplate\tmap\tZ\ttype\tq_e\n")
        for name, (_, copies) in items.items():
            t = tables[name]
            n = len(t["q"])
            for xyz in copies:
                mol = len(instances) + 1
                instances.append(dict(name=name, start_id=offset + 1, molecule=mol))
                coords.append(xyz)
                molecules.extend([mol] * n)
                charges.extend(t["q"])
                masses.extend(MASS[z] for z in t["z"])
                typ.extend(ids[name])
                if amoeba:
                    if len(t["tinker"]) != n:
                        raise ValueError("Incorrect Tinker site count")
                    tinker.extend(t["tinker"])
                for i, (z, q, k) in enumerate(zip(t["z"], t["q"], ids[name], strict=True), 1):
                    f.write(f"{offset + i}\t{mol}\t{name}\t{i}\t{z}\t{k}\t{q:.17g}\n")
                bonds.extend((i + offset, j + offset) for i, j in t["bonds"])
                offset += n
    x = np.concatenate(coords)
    if abs(np.sum(charges)) > 1e-10 * len(instances):
        raise ValueError("Invalid net charge")
    atoms = dict(
        id=np.arange(1, offset + 1),
        type_id=np.asarray(typ),
        mass=np.asarray(masses),
        mol_id=np.asarray(molecules),
        charge=np.asarray(charges),
        x=x[:, 0],
        y=x[:, 1],
        z=x[:, 2],
    )
    if amoeba:
        atoms[frames.TINKER] = np.asarray(tinker, dtype=np.uint64)
    i, j = np.asarray(bonds).T
    links = dict(atomi=i, atomj=j, type_id=np.ones(len(bonds), dtype=np.int64))
    data = dict(atoms=atoms, bonds=links)
    f = mp.Frame({k: mp.Block(v) for k, v in data.items()})
    f.box = mp.Box(mp.core.Cell.lengths([box] * 3))
    (folder / "system.data").write_bytes(frames.encode(f, amoeba=amoeba))
    return instances, offset


def program(coefficients, steps, solver, save_every, grid, skin):
    return f"""units real
atom_style full
boundary p p p
bond_style zero
special_bonds lj/coul 0.0 0.0 0.0
read_data system.data
bond_coeff *
pair_style hybrid/overlay coul/long {CUT} table spline {grid}
pair_coeff * * coul/long
{chr(10).join(coefficients)}
pair_modify pair coul/long table 0
kspace_style {solver} {TOL[solver]}
neighbor {skin} bin
neigh_modify delay 0 every 1 check yes
timestep 0.1
fix bodies all rigid/nve molecule
thermo {save_every}
thermo_style custom step pe ecoul elong evdwl emol ke etotal
thermo_modify norm no lost error format float %.17g
dump audit all custom {save_every} frames.dump id mol type q xu yu zu fx fy fz
dump_modify audit sort id format float %.17g
run {steps}
"""


def export(folder, req, items, tables, ties, *, lock=LOCK, frozen=OUT):
    folder.mkdir()
    types, ids = site_types(tables, ties)
    box = req["box_A"]
    instances, n = frame(items, tables, ids, box, folder)
    solver, steps, every = (req[k] for k in ("solver", "steps", "save_every"))
    extra = {}
    if req.get("method") == "molecular":
        from native_tables.molecular import render

        text, knots, grid, tolerance, extra = render(folder, types, solver, steps, every)
    else:
        coeff, knots = curves(folder, types)
        grid = NATIVE
        tolerance = TOL[solver]
        text = program(coeff, steps, solver, every, grid, 1.5)
    (folder / "system.in").write_text(text)
    for key, table in tables.items():
        table["type_id"] = ids[key]
    params = save(
        folder / "parameters.json",
        dict(
            frozen=frozen,
            input=lock,
            templates=tables,
            instances=instances,
            units=["angstrom", "e", "kcal/mol"],
            box_A=box,
            permanent_rank=0,
            polarization=False,
            molecule_model="rigid",
            short_range="spherical valence delta + repulsion + damped dispersion",
        ),
    )
    save(
        folder / "deck.json",
        dict(
            files={k: digest(folder / k) for k in FILES},
            parameters=params,
            charges=digest(folder / "charges.tsv"),
            network_calls_per_step=0,
            steps=steps,
            save_every=every,
            solver=solver,
            tolerance=tolerance,
            atoms=n,
            molecules=len(instances),
            atom_types=len(types),
            curves=len(knots),
            knots=knots,
            minimum=INNER,
            taper=TAPER,
            cut=CUT,
            native_grid=grid,
            **extra,
        ),
    )
