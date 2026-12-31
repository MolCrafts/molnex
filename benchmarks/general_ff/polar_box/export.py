"""Compile time-independent intermolecular terms for rigid periodic AMOEBA in LAMMPS."""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import torch

from native_release import weights
from native_release.export import specialize
from native_tables import inference, periodic, schema
from native_tables.export import request
from nonbonded.identity import digest, save
from nonbonded.induction import ELECTRIC
from nonbonded.pair_export import CUT, INNER, TAPER, emit_curve, fields
from polar_box import pins

SPEC = "767bd19a6e8c72aef95e3266b1abd5f6ae77ba99b6d842e0aea13375c9cdf713"
FILES = ("system.in", "system.data", "system.table", "system.prm", "system.key")
CANDIDATES = ((48, 7), (64, 8), (80, 9))
ALPHA = 0.36
# In the 22Jul2025 update4 implementation, an equal splitting parameter
# reuses unscaled mesh derivatives from the induction solve. Request the
# independent polarization transform and verify against explicit Fourier sums.
POLAR_ALPHA = 0.37
GRID = 8193


def decode(req):
    if (
        not isinstance(req, dict)
        or req.get("mode") != "mutual"
        or req.get("solver") != "amoeba-pme"
        or "templates" not in req
        or "method" in req
    ):
        raise ValueError("Expected a periodic mutual request with solver amoeba-pme")
    # Reuse the overlay geometry checks (including graph diameter <= 3).
    # Only mapping and coordinates are returned by this function.
    elements, items = schema.decode(dict(req, mode="static", solver="ewald"))
    if req["box_A"] > 32 or req["steps"] > 4096:
        raise ValueError("Validated box interval (24,32] A and at most 4096 steps")
    if len({s for s, _ in items.values()}) != len(items):
        raise ValueError("Use one template with all copies of each mapped molecule")
    return elements, items


def curves(dest, types):
    # AMOEBA rewrites the special-neighbor mask in place (SBBITS15). Never
    # share that list with PairTable, which decodes the regular SBBITS. The
    # two distinct sets of type pairs request separate filtered lists.
    if len(types) < 2:
        raise ValueError("Need two or more site types for separate table lists")
    tags = {}
    lines = []
    with (dest / "system.table").open("w") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: short-range corrections\n")
        for i, j in itertools.combinations_with_replacement(range(len(types)), 2):
            a, b = types[i], types[j]
            tag = f"R{i + 1}_{j + 1}"
            tags[tag] = emit_curve(f, tag, periodic.pair(a, b), periodic.pair(b, a), ELECTRIC)
            lines.append(
                f"pair_coeff {i + 1} {j + 1} table {1 if i == j else 2} system.table {tag}"
            )
    return lines, tags


def structure(dest, items, tables, types, box):
    offset = 1
    for name, table in tables.items():
        if len(table["alpha"]) != len(table["q"]):
            raise ValueError(f"Incomplete induced dipoles on {name}")
        table["type_id"] = types[name]
        table["tinker"] = list(range(offset, offset + len(table["q"])))
        offset += len(table["q"])
    instances, n = periodic.frame(items, tables, types, box, dest, amoeba=True)
    prm = fields(tables, names=tuple(tables)).replace("MOLNEX-DIMER", "MOLNEX-PERIODIC")
    (dest / "system.prm").write_text(prm)
    return instances, n


def keys(grid, order):
    if (grid, order) not in CANDIDATES:
        raise ValueError("Unknown PME candidate")
    return f"""cutoff {CUT}
ewald
ewald-alpha {ALPHA}
pewald-alpha {POLAR_ALPHA}
pme-order {order}
ppme-order {order}
pme-grid {grid}
polarization MUTUAL
polar-iter 250
polar-eps 1e-10
"""


def program(coeff, steps, every):
    return f"""units real
boundary p p p
atom_style amoeba
bond_style zero
dihedral_style none
fix kind all property/atom i_amtype ghost yes
fix classification all property/atom i_amgroup d_redID d_pval ghost yes
fix orientation all property/atom i_polaxe d2_xyzaxis 3
read_data system.data fix kind NULL "Tinker Types"
bond_coeff *
pair_style hybrid/overlay amoeba include mpole polar bond dihedral &
  table spline {GRID} table spline {GRID}
pair_coeff * * amoeba system.prm system.key
{chr(10).join(coeff)}
special_bonds lj 0.0 0.0 0.0 coul 0.5 0.5 0.5 one/five yes
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
compute parts all pair amoeba
timestep 0.1
fix bodies all rigid/nve molecule
thermo {every}
thermo_style custom step pe ecoul evdwl emol ke etotal c_parts[4] c_parts[5]
thermo_modify norm no lost error format float %.17g
dump audit all custom {every} frames.dump id mol type q xu yu zu fx fy fz
dump_modify audit sort id format float %.17g
run {steps}
"""


def render(dest, req, items, loaded, meta, mesh):
    net, w, proj = loaded
    if meta["mode"] != "mutual" or not meta["polarization"]:
        raise ValueError("Expected a frozen polarizable arm")
    states = {s: inference.observe(s, net) for s, _ in items.values()}
    tables = specialize(items, states, "mutual", w, proj, True)
    types, ids = periodic.site_types(tables, {s: v[3] for s, v in states.items()})
    dest.mkdir()
    instances, n = structure(dest, items, tables, ids, req["box_A"])
    coeff, knots = curves(dest, types)
    (dest / "system.key").write_text(keys(*mesh))
    (dest / "system.in").write_text(program(coeff, req["steps"], req["save_every"]))
    params = save(
        dest / "parameters.json",
        dict(
            templates=tables,
            instances=instances,
            box_A=req["box_A"],
            units=["angstrom", "e", "kcal/mol"],
            polarization=True,
            permanent_rank=0,
            molecule_model="rigid",
            input=meta["freeze"],
            frozen=meta["signed"],
            electric=ELECTRIC,
            thole=0.39,
        ),
    )
    deck = save(
        dest / "deck.json",
        dict(
            parameters=params,
            files={k: digest(dest / k) for k in FILES},
            charges=digest(dest / "charges.tsv"),
            solver=req["solver"],
            mesh=mesh,
            ewald_alpha=ALPHA,
            pewald_alpha=POLAR_ALPHA,
            network_calls_per_step=0,
            steps=req["steps"],
            atoms=n,
            atom_types=len(types),
            molecules=len(instances),
            save_every=req["save_every"],
            native_grid=GRID,
            cut=CUT,
            minimum=INNER,
            taper=TAPER,
            curves=len(coeff),
            knots=knots,
        ),
    )
    info = dict(
        meta,
        spec=SPEC,
        deck=deck,
        request=save(dest / "request.json", req),
        graphs=len(states),
        copies=len(instances),
        graph_calls_per_step=0,
    )
    save(dest / "inference.json", info)
    return info


def execute(root, req, version, destination=None, *, slice_only=False, mesh=None):
    elements, items = decode(req)
    meta = weights.plan(root, version, "mutual", elements)
    if destination is None:
        return meta
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp) / "selected"
        if slice_only:
            inference.copy_selection(root, work, meta)
        else:
            if mesh is None:
                if not pins.PROOFS.get(version):
                    raise ValueError("No verified periodic mesh yet")
                mesh = pins.MESH
            with torch.inference_mode():
                meta = render(work, req, items, weights.load(root, meta), meta, mesh)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        work.rename(destination)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--version", required=True, choices=sorted(pins.PROOFS))
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--plan", action="store_true")
    dest.add_argument("--slice", type=Path)
    dest.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    info = execute(
        args.weights,
        request(args.request),
        args.version,
        args.out or args.slice,
        slice_only=args.slice is not None,
    )
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
