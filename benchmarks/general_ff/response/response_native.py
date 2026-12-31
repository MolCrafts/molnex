"""Static rank-zero tables, optionally coupled to learned isotropic site responses.

The deck is a non-periodic electrostatic component test with all intramolecular
direct fields suppressed and all mutual induced dipoles coupled.  No MD code
or simulation engine is called during export.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from native_moments import TERMS, program, spherical_parameters

import chemistry
from chemistry import features, mapped_mol
from native_tables import frames
from packed import sha
from predict import graph, load_model

PROFILE = "molnex-neutral-response-1"
PARENT = "dfb7eb9dba28ca47025874c2dea3e5cb7c5c18752d48ddbaafa2f462bd1e2659"
CHOSEN = "5456421a81d8f0c69233416baa1fcc0ddec6d727914b761970150256ca5252ad"
Z = (1, 6, 7, 8, 16, 17)
MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 16: 32.06, 17: 35.45}
DAMPING = 0.39


def reader(path):
    # Do not import, open or initialize the optional branch in q-only mode.
    from response_core import EPOCHS, Readout

    if path is None or sha(path) != CHOSEN:
        raise ValueError("Need the selected static response head")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["parent"] != PARENT or state["arm"] != "context" or state["epoch"] != EPOCHS:
        raise ValueError("Wrong response setting")
    head = Readout("context")
    head.load_state_dict(state["weights"], strict=True)
    return head.eval().requires_grad_(False)


def parse(smiles):
    mol = mapped_mol(smiles)
    z = chemistry.numbers(mol)
    if (
        not set(z) <= set(Z)
        or chemistry.net_charge(mol) != 0
        or not 3 <= len(z) <= 23
        or any(mol.atoms["isotope"])
        or (mol.topology().neighbor_counts() > 6).any()
    ):
        raise ValueError("Expected a single explicit-H neutral molecule in the profile")
    f = features(mol)
    return mol, z, graph(z, f), f["pairs"].tolist()


@torch.inference_mode()
def rows(model, head, smiles):
    mol, z, g, bonds = parse(smiles)
    h = model.encoder(g)
    q = model.charges(g, h)
    return parameter_rows((mol, z, g, bonds), smiles, q, h, head)


@torch.inference_mode()
def parameter_rows(parsed, smiles, q, h, head):
    mol, z, g, bonds = parsed
    same = g["equivalent"][:, None] == g["equivalent"][None]
    if (
        not torch.isfinite(q).all()
        or abs(float(q.sum())) > 1e-10
        or (q[:, None] - q[None])[same].abs().max() > 1e-10
    ):
        raise ValueError("Incorrect molecular charge or symmetry")
    result = dict(
        smiles=smiles,
        z=z,
        bonds=bonds,
        diameter=int(chemistry.distance_matrix(mol).max()),
        q_e=q.tolist(),
    )
    if head is not None:
        avg = same.double() / same.sum(1, keepdim=True)
        idx = torch.tensor([Z.index(v) for v in z])
        alpha = head(idx, avg, h)
        if (
            not torch.isfinite(alpha).all()
            or (alpha <= 0.03).any()
            or (alpha >= 4.0).any()
            or (alpha[:, None] - alpha[None])[same].abs().max() > 1e-10
        ):
            raise ValueError("Invalid response parameters")
        result.update(alpha_A3=alpha.tolist(), thole=DAMPING)
    return result


def check_request(request):
    if (
        not isinstance(request, dict)
        or request.get("profile") != PROFILE
        or set(request)
        != {
            "profile",
            "electrostatics",
            "components",
        }
    ):
        raise ValueError("Unknown profile or extra interactions")
    flags = request["electrostatics"]
    if (
        not isinstance(flags, dict)
        or set(flags) != {"permanent_rank", "polarization", "penetration"}
        or type(flags["permanent_rank"]) is not int
        or flags["permanent_rank"] != 0
        or type(flags["polarization"]) is not bool
        or flags["penetration"] is not False
    ):
        raise ValueError("Only rank zero with optional mutual polarization is supported")
    templates = {}
    components = request["components"]
    if not isinstance(components, list) or not components:
        raise ValueError("Missing molecules")
    for r in components:
        if (
            not isinstance(r, dict)
            or set(r) not in ({"species", "smiles"}, {"species", "smiles", "xyz_A"})
            or not isinstance(r["species"], str)
            or not r["species"]
            or not isinstance(r["smiles"], str)
        ):
            raise ValueError("Incomplete molecular specification")
        if templates.setdefault(r["species"], r["smiles"]) != r["smiles"]:
            raise ValueError("Inconsistent species definition")
    if len(templates) != len(set(templates.values())):
        raise ValueError("Use one template name per mapped molecule")
    return flags["polarization"], templates


def make_tables(request, parent, optional=None):
    on, templates = check_request(request)
    if sha(parent) != PARENT:
        raise ValueError("Expected the frozen physical B5-all model")
    model, tag = load_model(parent)
    if tag != "b5":
        raise ValueError("Incompatible electrostatic model")
    head = reader(optional) if on else None
    return {name: rows(model, head, s) for name, s in templates.items()}


def geometry(entries, tables):
    space = mp.Box(mp.core.Cell.undefined())
    coords = []
    for r in entries:
        t = tables[r["species"]]
        if t["diameter"] > 3:
            raise ValueError(
                "This engine fixture excludes internal direct pairs up to 1-4 only"
            )
        x = np.array(r.get("xyz_A"), dtype=float)
        if x.shape != (len(t["z"]), 3) or not np.isfinite(x).all():
            raise ValueError("Missing or invalid coordinates")
        if "smiles" in t:
            mp.perceive.validate_stereo(mapped_mol(t["smiles"]), x)
        lengths = space.bond_lengths(x, t["bonds"])
        if min(lengths) < 0.55 or max(lengths) > 2.65:
            raise ValueError("Coordinates do not match this template")
        coords.append(x)
    xyz = np.concatenate(coords)
    low, high = space.pair_distance_bounds(xyz)
    if high > 11.5 or low < 0.55:
        raise ValueError("Fixture overlaps or reaches the switching region")
    return xyz


def write_prm(tables):
    settings = {**TERMS, "mpole-14-scale": "0", "polar-14-scale": "0", "polar-14-intra": "0"}
    sites = ((t, t["q_e"], t["alpha_A3"], t["thole"], False) for t in tables.values())
    return spherical_parameters("MOLNEX-RESP", settings, sites, MASS)


def write_data(entries, tables, xyz, on):
    parts = {}
    offset = 1
    for name, row in tables.items():
        masses = [MASS[z] for z in row["z"]]
        kinds = range(offset, offset + len(masses))
        parts[name] = (kinds, masses, row["q_e"], row["bonds"])
        offset += len(masses)
    return frames.cluster((parts[r["species"]] for r in entries), xyz, amoeba=on, padding=18.0)


def export(request, parent, dest, optional=None, *, tables_only=False):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    tables = make_tables(request, parent, optional)
    return emit(request, tables, dest, parent_hash=PARENT, tables_only=tables_only)


def emit(request, tables, dest, *, parent_hash, tables_only=False):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    on, names = check_request(request)
    if set(names) != set(tables) or any(("alpha_A3" in t) != on for t in tables.values()):
        raise ValueError("Mismatched response tables")
    files = {}
    if not tables_only:
        entries = request["components"]
        xyz = geometry(entries, tables)
        files.update(
            {"system.data": write_data(entries, tables, xyz, on), "system.in": program(on, on)}
        )
        if on:
            files.update(
                {
                    "system.prm": write_prm(tables),
                    "system.key": (
                        "cutoff 14\ntaper 12\npolarization MUTUAL\n"
                        "polar-iter 250\npolar-eps 1.0e-10\n"
                    ),
                }
            )
    manifest = dict(
        profile=PROFILE,
        parent=parent_hash,
        response=CHOSEN if on else None,
        rank=0,
        polarization=on,
        templates=len(tables),
        molecules=len(request["components"]),
        engine_files=sorted(files),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        target = Path(temp) / "export"
        target.mkdir()
        for name, txt in files.items():
            (target / name).write_text(txt)
        for name, item in (("request", request), ("sites", tables)):
            (target / (name + ".json")).write_text(
                json.dumps(item, indent=2, allow_nan=False) + "\n"
            )
        manifest["files"] = {p.name: sha(p) for p in sorted(target.iterdir())}
        (target / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        os.rename(target, dest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("request", "parent", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--response", type=Path)
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    print(
        export(
            json.loads(args.request.read_bytes()),
            args.parent,
            args.dest,
            args.response,
            tables_only=args.tables_only,
        )
    )
