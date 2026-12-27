"""Offline flexible export for native LAMMPS harmonic valence with AMOEBA multipoles."""

from __future__ import annotations

import tempfile
from pathlib import Path

from native_flexible import axes_native, harmonic
from native_rank import export as rank_export
from native_rank import selection
from native_tables import inference
from nonbonded.identity import digest, read, save
from rank_box import export as box

SPEC = "08de4fd1cf59d672b79c6321c78d83c7a94b6e9384ced4016864718698c813f9"
MODES = {
    "P0": ("30A", 0, True),
    "S1": ("30A", 1, False),
    "P1": ("30A", 1, True),
    "S2": ("60A", 2, False),
    "P2": ("60A", 2, True),
}
FIELDS = box.FIELDS | selection.SETTINGS | {"harmonic", "timestep_fs"}
VELOCITY = "velocity_A_fs"


def decode(req):
    if not isinstance(req, dict) or set(req) not in (FIELDS, FIELDS | {VELOCITY}):
        raise ValueError(
            "Supply a cubic periodic cell, valence table, timestep and explicit settings"
        )
    cfg = selection.flags(
        dict({k: req[k] for k in selection.SETTINGS}, steps=req["steps"], molecules=[])
    )
    if (cfg["short_range"], cfg["permanent_rank"], cfg["polarization"]) not in MODES.values():
        raise ValueError("Unsupported flexible profile")
    if type(req["timestep_fs"]) not in (float, int) or req["timestep_fs"] not in (0.05, 0.025):
        raise ValueError("Only 0.05 or 0.025 fs is supported")
    if VELOCITY in req and req[VELOCITY] is None:
        raise ValueError("Remove the velocity field to start at rest")
    sc = {k: req[k] for k in box.FIELDS}
    elements, items = box.cell.decode(dict(sc, mode="mutual", solver="amoeba-pme"))
    terms = harmonic.decode(req["harmonic"], items, req["permanent_rank"])
    velocities = harmonic.velocities(req.get(VELOCITY), items)
    return cfg, items, elements, terms, velocities


def native(code, coeff, dt):
    replacements = (
        ("bond_style zero", "bond_style harmonic\nangle_style harmonic"),
        ("bond_coeff *\n", coeff + "\n"),
        ("timestep 0.1", f"timestep {dt}"),
        (
            "fix bodies all rigid/nve molecule"
            if "rigid/nve" in code
            else "fix evaluate all nve",
            "fix advance all nve",
        ),
        ("c_parts[4] c_parts[5]", "c_parts[4] c_parts[5] ebond eangle"),
    )
    for old, new in replacements:
        if code.count(old) != 1:
            raise ValueError("Changed native input format")
        code = code.replace(old, new)
    code = code.replace("unfix evaluate\n", "unfix advance\n")
    return code


def fast(text, active):
    old = box.cell.keys(*box.MESH)
    if not active:
        old = (
            "\n".join(
                s for s in old.splitlines() if not s.startswith(("polar", "pewald", "ppme"))
            )
            + "\n"
        )
    if text != old:
        raise ValueError("Unexpected solver input")
    return (
        text.replace("pme-order 8", "pme-order 7")
        .replace("pme-grid 64", "pme-grid 36")
        .replace("polar-eps 1e-10", "polar-eps 1e-6")
    )


def render(dest, req, items, model, meta, terms, vel, quick):
    h = box.render(dest, req, items, model, meta, box.MESH)
    d = read(dest / "deck.json", h["deck"])
    p = read(dest / "parameters.json", d["parameters"])
    if h["graphs"] != len(items) or h["graph_calls_per_step"] or d["network_calls_per_step"]:
        raise ValueError("Invalid template or extra network inference")
    tables = {name: p["templates"][name] for name in items}
    for name, row in tables.items():
        row["frames"] = axes_native.encode(row)
        if max(axes_native.errors(row, items[name][1])) >= 1e-10:
            raise ValueError("Inexact local multipole transfer")
    (dest / "system.prm").write_text(rank_export.parameters(tables, name="MOLNEX-FLEXIBLE"))
    coeff, nb, na = harmonic.write(dest / "system.data", p["instances"], terms, vel)
    path = dest / "system.in"
    path.write_text(native(path.read_text(), coeff, req["timestep_fs"]))
    if quick:
        key = dest / "system.key"
        key.write_text(fast(key.read_text(), req["polarization"]))
        d["mesh"] = [36, 7]
    p.update(
        molecule_model="flexible",
        extension=SPEC,
        harmonic=terms,
        harmonic_units=dict(
            bonds=["map", "map", "kcal/(mol A^2)", "angstrom"],
            angles=["map", "map", "map", "kcal/(mol rad^2)", "degree"],
            formula="K*(q-q0)^2",
        ),
    )
    d.update(
        files={k: digest(dest / k) for k in d["files"]},
        extension=SPEC,
        bonds=nb,
        angles=na,
        timestep_fs=req["timestep_fs"],
        parameters=save(dest / "parameters.json", p),
    )
    h.update(extension=SPEC, deck=save(dest / "deck.json", d))
    save(dest / "inference.json", h)
    return h


def execute(root, req, destination=None, *, slice_only=False, quick=False):
    cfg, items, elements, terms, vel = decode(req)
    plan = selection.plan(root, cfg, elements)
    if destination is None:
        return plan
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "files"
        if slice_only:
            inference.copy_selection(root, stage, plan)
        else:
            plan = render(
                stage, req, items, selection.load(root, plan), plan, terms, vel, quick
            )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return plan
