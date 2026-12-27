"""Static physical monopoles with an optional valence cloud, for small isolated systems."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from native_moments import TERMS, program, spherical_parameters
from response_native import MASS, PARENT, geometry, parse, write_data

import chemistry
from pair_panel import digest, read, write
from predict import load_model
from spherical import GRID

PROFILE = "molnex-neutral-penetration-1"


def validate(request):
    if (
        not isinstance(request, dict)
        or set(request) != {"profile", "components", "electrostatics"}
        or request["profile"] != PROFILE
    ):
        raise ValueError("Expected a spherical charge-density request")
    flags = request["electrostatics"]
    if (
        not isinstance(flags, dict)
        or set(flags) != {"permanent_rank", "polarization", "penetration"}
        or type(flags["permanent_rank"]) is not int
        or flags["permanent_rank"] != 0
        or flags["polarization"] is not False
        or type(flags["penetration"]) is not bool
    ):
        raise ValueError(
            "Only physical monopoles with optional charge penetration are supported"
        )
    items = request["components"]
    if not isinstance(items, list) or not items:
        raise ValueError("Missing system")
    unique = {}
    for entry in items:
        if not isinstance(entry, dict) or set(entry) not in (
            {"species", "smiles"},
            {"species", "smiles", "xyz_A"},
        ):
            raise ValueError("Expected a named component and mapped graph")
        tag, smiles = entry["species"], entry["smiles"]
        if not all(isinstance(k, str) and k.strip() for k in (tag, smiles)):
            raise ValueError("Missing species or mapped graph")
        if unique.setdefault(tag, smiles) != smiles:
            raise ValueError("Inconsistent species name")
    if len(unique) != len(set(unique.values())):
        raise ValueError("Duplicate template")
    return flags["penetration"], unique


@torch.inference_mode()
def predict_sites(smiles, net, on):
    mol, z, g, bonds = parse(smiles)
    site = dict(
        z=z, bonds=bonds, diameter=int(chemistry.distance_matrix(mol).max()), smiles=smiles
    )
    if on:
        raw = net(g)
        q = raw["charge"]
        k = raw["shell_inverse_width"].gather(1, net.slots[g["z"]][:, None] - 1).flatten()
        core = q + raw["valence"]
        grid = torch.round(k / GRID) * GRID
        if not (
            torch.isfinite(grid).all()
            and (grid > 0).all()
            and torch.isfinite(core).all()
            and (core > 0).all()
            and (raw["valence"] > 0).all()
        ):
            raise ValueError("Invalid core or cloud")
        site.update(core_e=core.tolist(), exponent_inv_A=grid.tolist())
    else:
        q = net.direct(g)
    if not torch.isfinite(q).all() or not abs(float(q.sum())) < 1e-10:
        raise ValueError("Charge conservation failure")
    site["q_e"] = q.tolist()
    return site


def prm(tables):
    settings = {**TERMS, "mpole-14-scale": "0"}
    sites = ((t, t["q_e"], [0.0] * len(t["z"]), None, True) for t in tables.values())
    return spherical_parameters("MOLNEX-CLOUD", settings, sites, MASS)


def script(on, xyz):
    # Use a pinned native component selector, with no polar, charge-transfer or vdW terms.
    text = program(on, False).split("dump checks", 1)[0]
    if on:
        text = text.replace("pair_style amoeba", "pair_style hippo").replace(
            "pair amoeba", "pair hippo"
        )
    lines = [text]
    for j, x in enumerate(xyz):
        if j:
            for i, (a, b, c) in enumerate(x, 1):
                lines.append(f"set atom {i} x {a:.17g} y {b:.17g} z {c:.17g}")
        lines += [
            "run 0 post no",
            f"write_dump all custom frame.{j} id x y z fx fy fz modify sort id format float %.17g",
        ]
    return "\n".join(lines) + "\n"


def store(request, tables, dest, *, frames=(), tables_only=False, parent_hash=PARENT):
    on, unique = validate(request)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if set(tables) != set(unique):
        raise ValueError("Unmatched templates")
    for name, t in tables.items():
        fields = {"z", "q_e", "bonds", "diameter", "smiles"}
        if on:
            fields.update({"core_e", "exponent_inv_A"})
        if (
            set(t) != fields
            or t["smiles"] != unique[name]
            or len(t["q_e"]) != len(t["z"])
            or not np.isfinite(t["q_e"]).all()
            or not abs(sum(t["q_e"])) < 1e-10
        ):
            raise ValueError("Unexpected fields, graph or physical charge")
        if on:
            c = np.array(t["core_e"])
            k = np.array(t["exponent_inv_A"])
            if (
                c.shape != k.shape
                or c.shape != (len(t["z"]),)
                or not np.isfinite(c).all()
                or (c <= t["q_e"]).any()
                or (c <= 0).any()
                or (k <= 0).any()
                or not np.isfinite(k).all()
                or not np.array_equal(k, np.rint(k / GRID) * GRID)
            ):
                raise ValueError("Incorrect core, valence population or exponent grid")
    files = {}
    items = request["components"]
    xyz = []
    if not tables_only:
        xyz = [geometry(items, tables)]
        for coordinates in frames:
            step = [dict(r, xyz_A=pos) for r, pos in zip(items, coordinates, strict=True)]
            frame = geometry(step, tables)
            if (np.abs(frame - xyz[0]) >= 17).any():
                raise ValueError("Moving outside static box")
            xyz.append(frame)
        files["system.data"] = write_data(items, tables, xyz[0], on)
        files["system.in"] = script(on, xyz)
        if on:
            files["system.prm"] = prm(tables)
            files["system.key"] = "cutoff 14\ntaper 12\n"
    spec = dict(
        profile=PROFILE,
        templates=len(unique),
        molecules=len(items),
        parent=parent_hash,
        penetration=on,
        engine_files=sorted(files),
        frames=len(xyz),
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "tables"
        folder.mkdir()
        for name, text in files.items():
            (folder / name).write_text(text)
        write(folder / "request.json", request)
        write(folder / "sites.json", tables)
        spec["files"] = {p.name: digest(p) for p in sorted(folder.iterdir())}
        write(folder / "manifest.json", spec)
        os.rename(folder, dest)
    return spec


def export(request, parent, dest, *, tables_only=False):
    on, templates = validate(request)
    if digest(parent) != PARENT:
        raise ValueError("Need the original B5-all physical density parent")
    net, tag = load_model(parent)
    if tag != "b5":
        raise ValueError("Expected a physical model")
    rows = {k: predict_sites(s, net, on) for k, s in templates.items()}
    return store(request, rows, dest, tables_only=tables_only)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("request", "parent", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    out = export(read(args.request), args.parent, args.dest, tables_only=args.tables_only)
    print(json.dumps(out))
