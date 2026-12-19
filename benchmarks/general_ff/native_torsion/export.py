"""Compile fixed molecular parameters, proper torsions and two independently scaled radial terms."""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path

import numpy as np

from native_flexible import export as base
from native_rank import selection
from native_tables import inference, periodic
from native_torsion import topology
from nonbonded.identity import digest, read, save
from nonbonded.induction import ELECTRIC
from nonbonded.pair_export import CUT, INNER, TAPER, emit_curve, pair_value

SPEC = "1eec1a951016eb25875c7f7d3b9fda9d78df5c4b22182db9c03df15acced4a7e"


def unique(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected LAMMPS export layout")
    return text.replace(old, new)


def parts(a, b):
    """Split W + C into one scaled 1–4 table and one positive complementary table.

    W contains A_i*A_j and D_i*D_j products. Modify one partner only.
    C is linear in ELECTRIC. The subsystems sum to the original curve for
    every distance, including the taper. No bare multipoles enter these tables.
    """
    q = topology.SCALED["permanent_and_penetration"]
    w = topology.SCALED["repulsion_and_dispersion"]
    return [
        (a * np.array([1, 1, 1, u, 1, u, 1]), b, ELECTRIC * v) for u, v in ((w, q), (1 - w, 1 - q))
    ]


def validate(a, b, rows):
    x = np.r_[np.geomspace(INNER, TAPER, 79), np.linspace(TAPER, CUT, 21)]
    target = np.array(pair_value(x, a, b, ELECTRIC))
    short = np.array(pair_value(x, a, b, 0.0))
    first, second = [np.array(pair_value(x, *r)) for r in rows]
    scaled = short / 2.0 + (target - short) * (5.0 / 6.0)
    delta = max(
        float(np.max(np.abs(g - e) / (1 + np.abs(e))))
        for g, e in ((first + second, target), (first, scaled))
    )
    if not delta < 1e-10:
        raise ValueError("Broken curve decomposition")
    return delta


def representatives(p, count):
    mapping = {}
    for row in p["templates"].values():
        for i, tid in enumerate(row["type_id"]):
            mapping.setdefault(tid, (row, i))
    if set(mapping) != set(range(1, count + 1)) or count < 2:
        raise ValueError("Invalid radial site types")
    return mapping


def dual(dest, p, d, program):
    pairs = representatives(p, d["atom_types"])
    grid = f"table spline {d['native_grid']}"
    # As with the periodic rigid writer, keep PairTable on its own filtered
    # neighbor lists. The AMOEBA pair style encodes 1–5 masks differently.
    program = unique(program, grid + " " + grid, " ".join([grid] * 4))
    knots = {}
    relative = 0.0
    with (dest / "system.table").open("w") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: scaled 1-4 and complement\n")
        for i, j in itertools.combinations_with_replacement(sorted(pairs), 2):
            a = periodic.pair(pairs[i], pairs[j])
            b = periodic.pair(pairs[j], pairs[i])
            rows = parts(a, b)
            relative = max(relative, validate(a, b, rows))
            first = 1 if i == j else 2
            old = f"pair_coeff {i} {j} table {first} system.table R{i}_{j}\n"
            code = []
            for m, (label, fields) in enumerate(zip(("A", "B"), rows, strict=True)):
                tag = f"{label}{i}_{j}"
                knots[tag] = emit_curve(f, tag, *fields)
                code.append(f"pair_coeff {i} {j} table {first + 2 * m} system.table {tag}\n")
            program = unique(program, old, "".join(code))
    flags = ["special_bonds lj 0.0 0.0 0.5 coul 0.5 0.5 0.5 one/five yes"]
    flags.extend(
        f"pair_modify pair table {i} special lj 0.0 0.0 {factor}"
        for i, factor in enumerate(("1.0", "1.0", "0.0", "0.0"), 1)
    )
    program = unique(
        program, "special_bonds lj 0.0 0.0 0.0 coul 0.5 0.5 0.5 one/five yes", "\n".join(flags)
    )
    if len(knots) != 2 * d["curves"]:
        raise ValueError("Missing type pairs")
    d.update(curves=len(knots), knots=knots, curve_test=relative)
    return program


def render(dest, req, items, model, meta, terms, vel, quick):
    h = base.render(dest, req, items, model, meta, terms, vel, quick)
    d = read(dest / "deck.json", h["deck"])
    p = read(dest / "parameters.json", d["parameters"])
    coeff, count = topology.write_dihedrals(dest / "system.data", p["instances"], terms)
    path = dest / "system.in"
    code = unique(path.read_text(), "dihedral_style none", "dihedral_style harmonic")
    code = unique(
        code, "pair_style hybrid/overlay", "\n".join(coeff) + "\npair_style hybrid/overlay"
    )
    code = unique(code, "ebond eangle\n", "ebond eangle edihed\n")
    scale = req["scale14"]
    if scale == topology.SCALED:
        code = dual(dest, p, d, code)
    path.write_text(code)
    prm = dest / "system.prm"
    number = scale["permanent_and_penetration"]
    text = unique(prm.read_text(), "mpole-14-scale 0\n", f"mpole-14-scale {number:.17g}\n")
    prm.write_text(unique(text, "mpole-15-scale 0\n", "mpole-15-scale 1\n"))
    p["harmonic_units"].update(
        dihedrals=["map"] * 4 + ["kcal/mol", "sign", "multiplicity"],
        proper_formula="K*(1 + d*cos(n*phi))",
    )
    p.update(
        extension=SPEC, scale14=scale, one_five="full permanent and radial, no intragroup field"
    )
    d.update(
        extension=SPEC,
        scale14=scale,
        files={k: digest(dest / k) for k in d["files"]},
        dihedrals=count,
        parameters=save(dest / "parameters.json", p),
    )
    h.update(extension=SPEC, scale14=scale, deck=save(dest / "deck.json", d))
    save(dest / "inference.json", h)
    return h


def execute(root, req, destination=None, *, slice_only=False, quick=False):
    cfg, items, elements, terms, vel = topology.decode(req)
    selected = selection.plan(root, cfg, elements)
    plan = dict(selected, scale14=req["scale14"], extension=SPEC)
    if destination is None:
        return plan
    dest = Path(destination)
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "files"
        if slice_only:
            inference.copy_selection(root, staged, plan)
        else:
            plan = render(
                staged, req, items, selection.load(root, selected), selected, terms, vel, quick
            )
        if dest.is_symlink() or dest.exists():
            raise FileExistsError(dest)
        staged.rename(dest)
    return plan
