"""Write ordinary LAMMPS AMOEBA files for a fixed periodic rigid geometry."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from axes import recipes
from native_rank import export as finite
from native_rank import frames, selection
from native_release.export import specialize
from native_tables import inference, periodic
from native_tables.export import request
from nonbonded.identity import digest, save
from nonbonded.induction import ELECTRIC, THOLE
from nonbonded.pair_export import CUT, INNER, TAPER
from polar_box import export as cell

SPEC = "6459b12d52585581b749374e99d0610e465df6dabd759f5ec94d5846913b2029"
FIELDS = {"templates", "box_A", "steps", "save_every"}
MESH = (64, 8)


def congruent(points):
    """Least-squares proper rotation, checked in original atom order."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or not len(points) or points.shape[-1] != 3:
        raise ValueError("Expected copies with matching atom rows")
    for copy in points:
        pose = mp.op.superpose(points[0], copy)
        fitted = mp.op.transform_points(points[0], pose.rotation, pose.translation)
        if np.max(np.abs(fitted - copy)) > 1e-8:
            raise ValueError("High-rank copies require one geometry up to a proper rotation")


def decode(req):
    if not isinstance(req, dict) or set(req) != FIELDS | selection.SETTINGS:
        raise ValueError("Supply a periodic cell and explicit multipole settings")
    cfg = selection.flags(
        dict({k: req[k] for k in selection.SETTINGS}, steps=req["steps"], molecules=[])
    )
    if cfg["short_range"] not in selection.READOUTS or not cfg["penetration"]:
        raise ValueError(
            "Periodic high-rank export requires a sealed readout matched to the permanent rank"
        )
    if not cfg["permanent_rank"] and not cfg["polarization"]:
        raise ValueError("Use the molecular Coulomb selection in release 36 for rank-zero S")
    model = {k: req[k] for k in FIELDS}
    elements, items = cell.decode(dict(model, mode="mutual", solver="amoeba-pme"))
    if cfg["permanent_rank"]:
        for _, coords in items.values():
            congruent(coords)
    return cfg, items, elements


@torch.inference_mode()
def predict(items, model, meta):
    net, w, proj = model
    states, coeff = {}, {}
    rank = meta["settings"]["permanent_rank"]
    for s, _ in items.values():
        if s in states:
            raise ValueError("Duplicate template")
        info, g, ties, result, hidden = inference.evaluate_graph(s, net)
        states[s] = inference.describe(s, info, ties, result, hidden)
        if rank:
            raw = result["physical"]["coefficients"].numpy()
            if raw.shape != (len(info["z"]), [0, 2, 5][rank]) or not np.isfinite(raw).all():
                raise ValueError("Incorrect multipole head")
            axes = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
            coeff[s] = dict(coeff=raw.tolist(), recipe=axes.tolist())
    tables = specialize(items, states, meta["mode"], w, proj, True)
    types, ids = periodic.site_types(tables, {s: v[3] for s, v in states.items()})
    for name, (s, copies) in items.items():
        row = tables[name]
        row.update(coeff.get(s, {}))
        row["frames"] = frames.project(row, copies[0])
    return tables, types, ids, len(states)


def structure(dest, items, tables, ids, box):
    start = 1
    for name, row in tables.items():
        row["type_id"] = ids[name]
        row["tinker"] = list(range(start, start + len(row["q"])))
        start += len(row["q"])
    instances, n = periodic.frame(items, tables, ids, box, dest, amoeba=True)
    (dest / "system.prm").write_text(finite.parameters(tables))
    return instances, n


def input_text(req, coeff, mesh):
    program = cell.program(coeff, req["steps"], req["save_every"])
    key = cell.keys(*mesh)
    if not req["polarization"]:
        program = program.replace("include mpole polar bond", "include mpole bond")
        key = (
            "\n".join(
                line
                for line in key.splitlines()
                if not line.startswith(("polar", "pewald", "ppme"))
            )
            + "\n"
        )
    if req["steps"] == 0:
        program = (
            program.replace("fix bodies all rigid/nve molecule", "fix evaluate all nve")
            + "unfix evaluate\n"
        )
    return program, key


def render(dest, req, items, loaded, meta, mesh):
    if meta["settings"] != {k: req[k] for k in selection.SETTINGS}:
        raise ValueError("Settings mismatch")
    dest.mkdir()
    tables, types, ids, count = predict(items, loaded, meta)
    instances, n = structure(dest, items, tables, ids, req["box_A"])
    coeff, knots = cell.curves(dest, types)
    program, key = input_text(req, coeff, mesh)
    (dest / "system.in").write_text(program)
    (dest / "system.key").write_text(key)
    polar = req["polarization"]
    params = save(
        dest / "parameters.json",
        dict(
            templates=tables,
            instances=instances,
            box_A=req["box_A"],
            polarization=polar,
            permanent_rank=req["permanent_rank"],
            penetration=True,
            units=["angstrom", "e", "kcal/mol"],
            dipole_unit="e angstrom",
            quadrupole_unit="e angstrom^2",
            convention="Buckingham",
            molecule_model="rigid",
            electric=ELECTRIC,
            thole=THOLE if polar else None,
            frozen=selection.READOUTS[req["short_range"]],
            base=selection.R1,
        ),
    )
    deck = save(
        dest / "deck.json",
        dict(
            files={k: digest(dest / k) for k in cell.FILES},
            parameters=params,
            charges=digest(dest / "charges.tsv"),
            mesh=list(mesh),
            solver="amoeba-pme",
            ewald_alpha=cell.ALPHA,
            pewald_alpha=cell.POLAR_ALPHA if polar else None,
            network_calls_per_step=0,
            steps=req["steps"],
            atoms=n,
            atom_types=len(types),
            molecules=len(instances),
            save_every=req["save_every"],
            native_grid=cell.GRID,
            cut=CUT,
            minimum=INNER,
            taper=TAPER,
            curves=len(coeff),
            knots=knots,
        ),
    )
    report = dict(
        meta,
        periodic_spec=SPEC,
        deck=deck,
        request=save(dest / "request.json", req),
        graphs=count,
        copies=len(instances),
        graph_calls_per_step=0,
    )
    save(dest / "inference.json", report)
    return report


def execute(root, req, destination=None, *, slice_only=False, mesh=MESH):
    cfg, items, elements = decode(req)
    plan = selection.plan(root, cfg, elements)
    if destination is None:
        return plan
    dst = Path(destination)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        target = Path(tmp) / "files"
        if slice_only:
            inference.copy_selection(root, target, plan)
        else:
            plan = render(target, req, items, selection.load(root, plan), plan, mesh)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        target.rename(dst)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--plan", action="store_true")
    out.add_argument("--slice", type=Path)
    out.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    meta = execute(
        a.weights, request(a.request), a.out or a.slice, slice_only=a.slice is not None
    )
    print(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
