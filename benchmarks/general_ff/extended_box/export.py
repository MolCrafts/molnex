"""Compile fixed-conformation multipolar molecules for stock periodic LAMMPS."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_rank import reference, selection
from native_tables import frames, inference, oracle, schema
from native_tables.export import request
from nonbonded.identity import digest, parse, read, save
from nonbonded.induction import ELECTRIC, exclusions
from rank_box import export as box

SPEC = "0e5e800ad4f8ef9deed940fffb7a70febad14423b6502fb6456461fb94bb3e75"
VELOCITY = "velocity_A_fs"
MODES = {
    ("30A", 0, True),
    ("30A", 1, False),
    ("30A", 1, True),
    ("60A", 2, False),
    ("60A", 2, True),
}


def velocities(req, items):
    """Optional center-of-mass velocities in request order, no initial angular motion."""
    if VELOCITY not in req:
        return None
    vectors = req[VELOCITY]
    if not isinstance(vectors, dict) or set(vectors) != set(items):
        raise ValueError("Supply one list of translational velocities per template")
    arrays = []
    for key, (_, copies) in items.items():
        v = np.asarray(vectors[key])
        if (
            v.shape != (len(copies), 3)
            or v.dtype.kind not in "ifu"
            or not np.isfinite(v).all()
            or any(type(z) not in (float, int) for row in vectors[key] for z in row)
        ):
            raise ValueError("Expected one numerical vector per body in angstrom/fs")
        arrays.append(np.repeat(v.astype(float), copies.shape[1], axis=0))
    return np.concatenate(arrays)


def decode(req):
    if not isinstance(req, dict) or set(req) - {VELOCITY} != box.FIELDS | selection.SETTINGS:
        raise ValueError("Expected the complete periodic rigid request")
    cfg = selection.flags(
        dict({k: req[k] for k in selection.SETTINGS}, steps=req["steps"], molecules=[])
    )
    if (cfg["short_range"], cfg["permanent_rank"], cfg["polarization"]) not in MODES:
        raise ValueError("Unsupported matched readout, rank or polarization")
    # The molecular schema also checks the full diameter against the real-space cutoff.
    model = {k: req[k] for k in box.FIELDS}
    elements, items = schema.decode(
        dict(model, mode="static", solver="ewald", method="molecular")
    )
    if (
        req["box_A"] > 32
        or req["steps"] > 4096
        or len({s for s, _ in items.values()}) != len(items)
        or any(parse(s)["net"] for s, _ in items.values())
    ):
        raise ValueError(
            "Need distinct neutral templates, side at most 32 Å and at most 4096 steps"
        )
    for _, copies in items.values():
        box.congruent(copies)
    return cfg, items, elements, velocities(req, items)


def within(row):
    """Indices for isolated permanent and PairTable terms, in atom map order."""
    size = len(row["z"])
    top = mp.Topology(size)
    for i, j in row["bonds"]:
        if not 0 <= i < size or not 0 <= j < size or i == j:
            raise ValueError("Invalid bond")
    top.add_bonds(row["bonds"])
    depth = top.distance_matrix()
    if (
        top.n_components != 1
        or top.n_bonds != len(row["bonds"])
        or not np.array_equal(depth <= 4, exclusions(row))
    ):
        raise ValueError("Mismatched bond graph and atom mapping")
    return np.triu(depth > 4, 1), np.triu(depth > 3, 1)


def endpoints(row, i, j):
    def source(l, r):
        block = row["blocks"].index(row["category"][r])
        return [row[k][l] for k in ("q", "core", "grid")] + row["abcd"][l][block]

    return torch.tensor(
        [source(l, r) for l, r in zip(i, j, strict=True)], dtype=torch.double
    ).reshape(-1, 7)


def isolated(row, coords, box_A):
    """Only constant energies inside the primary rigid body. No induced-field shifts."""
    permanent, radial = within(row)
    x = torch.as_tensor(coords, dtype=torch.double)[None]
    i, j = np.nonzero(permanent)
    q = x.new_tensor(row["q"])
    dipole, quad = reference.moments({"body": row}, x, original=True)
    offset = ELECTRIC * reference.permanent(
        x, q, dipole, quad, torch.from_numpy(i), torch.from_numpy(j)
    )
    u, v = np.nonzero(radial)
    short = oracle.short(
        x,
        box_A,
        torch.from_numpy(u),
        torch.from_numpy(v),
        endpoints(row, u, v),
        endpoints(row, v, u),
        electric=ELECTRIC,
    )
    if not torch.isfinite(torch.cat([offset, short])).all():
        raise ValueError("Non-finite isolated energy")
    return dict(
        permanent_pairs=len(i),
        radial_pairs=len(u),
        permanent=offset.item(),
        radial=short.item(),
    )


@torch.inference_mode()
def reference_zero(params, items):
    by_name = {}
    total = 0.0
    for name, row in params["templates"].items():
        s, x = items[name]
        if s != row["smiles"]:
            raise ValueError("Changed template")
        rec = isolated(row, x[0], params["box_A"])
        by_name[name] = dict(rec, copies=len(x))
        total += len(x) * (rec["permanent"] + rec["radial"])
    if not np.isfinite(total):
        raise ValueError("Invalid reference energy")
    return dict(templates=by_name, unit="kcal/mol", reference_pe=total, rigid_only=True)


def write_velocity(data, values):
    frame = frames.with_velocity(data, values)
    data.write_bytes(frames.encode(frame, amoeba=True))


def render(dest, req, items, model, meta, values):
    info = box.render(dest, req, items, model, meta, box.MESH)
    deck = read(dest / "deck.json", info["deck"])
    params = read(dest / "parameters.json", deck["parameters"])
    if (
        info["graphs"] != len(items)
        or info["graph_calls_per_step"]
        or deck["network_calls_per_step"]
    ):
        raise ValueError("Invalid template reuse")
    if values is not None:
        if values.shape != (deck["atoms"], 3):
            raise ValueError("Atom count mismatch")
        write_velocity(dest / "system.data", values)
        deck["files"]["system.data"] = digest(dest / "system.data")
    offset = reference_zero(params, items)
    params.update(interaction=offset, extension=SPEC)
    code = dest / "system.in"
    with code.open("a") as stream:
        stream.write(
            f"variable isolated equal {offset['reference_pe']:.17g}\n"
            "variable interaction equal pe-v_isolated\n"
            'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
        )
    deck["files"]["system.in"] = digest(code)
    deck.update(extension=SPEC, parameters=save(dest / "parameters.json", params))
    info.update(extension=SPEC, deck=save(dest / "deck.json", deck), interaction=offset)
    save(dest / "inference.json", info)
    return info


def execute(root, req, destination=None, *, slice_only=False):
    cfg, items, elements, v = decode(req)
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
            plan = render(stage, req, items, selection.load(root, plan), plan, v)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--plan", action="store_true")
    dest.add_argument("--slice", type=Path)
    dest.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    info = execute(
        a.weights, request(a.request), a.slice or a.out, slice_only=a.slice is not None
    )
    print(json.dumps(info, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
