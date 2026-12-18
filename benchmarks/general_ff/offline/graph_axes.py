"""Preserve graph multipole derivatives on isolated native single points."""

from __future__ import annotations

import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

import axes
from native_flexible import axes_native
from native_flexible.harmonic import KINDS
from native_rank import export as native
from nonbonded.identity import digest, read, save
from offline.outputs import compact, readback

MODES = ("auto", "graph", "projected")


# Number of live references before eliminating any algebraic zeros.
ARITY = {
    axes.NONE: 0,
    axes.ZX: 2,
    axes.AXIAL: 1,
    axes.BISECT: 2,
    axes.PAIR: 3,
    axes.THREE: 3,
    axes.NORMAL: 3,
    axes.LINE: 2,
}


def effective(rule, coeff, center, n):
    """Reduce only identities that hold under displacement and atom exchange."""
    if (
        not isinstance(rule, (list, tuple))
        or len(rule) != 4
        or any(type(i) is not int for i in rule)
        or rule[0] not in ARITY
        or not isinstance(coeff, list)
        or len(coeff) not in (2, 5)
        or any(type(x) not in (int, float) for x in coeff)
        or not np.isfinite(coeff).all()
    ):
        raise ValueError("Invalid graph frame or coefficients")
    kind = rule[0]
    refs = rule[1 : 1 + ARITY[kind]]
    if len(set(refs)) != len(refs) or center in refs or any(i < 0 or i >= n for i in rule[1:]):
        raise ValueError("Invalid graph frame references")
    # PAIR has no signed x dipole or xz term. The difference of the tied
    # reference directions appears only in its biaxial quadrupole.
    if kind == axes.PAIR and (len(coeff) == 2 or coeff[3] == 0.0):
        return [axes.AXIAL, rule[1], center, center]
    # Reversal of a LINE or reflection of a NORMAL forbids all dipoles.
    if kind in (axes.NORMAL, axes.LINE) and (len(coeff) == 2 or coeff[2] == 0.0):
        return [axes.NONE, center, center, center]
    return rule


def graph_table(tables, x, mode):
    """Keep explicit site IDs. Only rotate how the same moments are represented."""
    if mode not in ("auto", "graph"):
        raise ValueError("Use auto or graph mode")
    pos = 0
    space = mp.Box(mp.core.Cell.undefined())
    audit = []
    reduced = []
    for name, row in tables.items():
        n = len(row["z"])
        xyz = x[pos : pos + n][None]
        if xyz.shape != (1, n, 3) or not np.isfinite(xyz).all() or len(row["frames"]) != n:
            raise ValueError("Invalid molecular coordinates or frames")
        if "recipe" not in row or len(row["recipe"]) != n or len(row["coeff"]) != n:
            raise ValueError("Missing graph multipoles")
        row["tinker"] = list(range(pos + 1, pos + 1 + n))
        selected = []
        for j, (rule, coeff, old) in enumerate(
            zip(row["recipe"], row["coeff"], row["frames"], strict=True)
        ):
            kind = rule[0]
            saved = None
            native_rule = effective(rule, coeff, j, n)
            if native_rule[0] in KINDS:
                if native_rule[0] != kind:
                    reduced.append(
                        dict(
                            molecule=name,
                            atom_id=pos + j + 1,
                            rule=kind,
                            native=KINDS[native_rule[0]],
                        )
                    )
                saved = axes_native.encode(dict(recipe=[native_rule], coeff=[coeff]))[0]
                refs = saved["atoms"]
                if len(refs) == 2:
                    sine, _ = space.bond_angle_components(xyz[0], [(refs[0], j, refs[1])])
                    if sine[0] < 1e-3:
                        saved = None
            if saved is None:
                if mode == "graph":
                    raise ValueError(
                        f"Site {pos + j + 1} has no stable exact native frame for graph rule {kind}"
                    )
                # This bonded rotation is an exact rigid multipole, with a
                # different internal force distribution under deformations.
                saved = dict(old, axis=("none", "z", "z-then-x")[len(old["atoms"])])
                audit.append(dict(molecule=name, atom_id=pos + j + 1, rule=kind))
            selected.append(saved)
        row["frames"] = selected
        errors = axes_native.errors(row, xyz)
        tolerance = 1e-7 if any(f.get("projection") for f in selected) else 1e-10
        if not np.isfinite(errors).all() or max(errors) > tolerance:
            raise ValueError(("Different laboratory moments", name, errors))
        pos += n
    if pos != len(x):
        raise ValueError("Unassigned atoms")
    return dict(
        requested=mode,
        atoms=pos,
        graph_sites=pos - len(audit),
        projected=audit,
        reduced=reduced,
        forces="rigid molecular force and torque only" if audit else "graph derivatives",
    )


def update(directory, mode):
    info, deck = readback(directory)
    table = directory / "parameters.json"
    params = read(table, deck["parameters"])
    if deck["steps"] != 0 or not params["interaction"]["rigid_only"]:
        raise ValueError("Graph axis specialization requires a finite single point")
    if params["settings"]["permanent_rank"] == 0:
        return info
    rows = params["molecules"]
    prm = directory / "system.prm"
    if not deck["amoeba"] or prm.read_text() != native.parameters(rows):
        raise ValueError("Input multipoles differ from the stored parameter table")
    audit = graph_table(rows, np.asarray(params["initial"]), mode)
    prm.write_text(native.parameters(rows))
    audit.update(
        previous=info["deck"],
        implementation=digest(__file__),
        axes=digest(axes_native.__file__),
    )
    params["axis_policy"] = info["axes"] = audit
    deck["files"]["system.prm"] = digest(prm)
    deck["parameters"] = save(table, params)
    info["deck"] = save(directory / "deck.json", deck)
    save(directory / "inference.json", info)
    return readback(directory)[0]


def generate(export, weights, req, dest, *, mode, sections):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if mode not in MODES or "molecules" not in req or req.get("steps", 0) != 0:
        raise ValueError("Use an isolated single-point request")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        src = Path(tmp) / "stage"
        info = export.execute(weights, req, src)
        if mode != "projected" and req["permanent_rank"]:
            info = update(src, mode)
        if sections:
            out = Path(tmp) / "sections"
            info = compact(src, out)
        else:
            out = src
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        out.rename(dest)
    return info
