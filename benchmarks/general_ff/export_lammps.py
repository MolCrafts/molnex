"""Apply a frozen per-template charge table to a copy of a LAMMPS charge data file."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from chemistry import features, mapped_mol
from packed import sha
from predict import graph, load_model, predict
from train import read_json, save_json

PROFILE = "lammps-real-charge-v1"


def fail(code, text):
    raise ValueError(f"{code} {text}")


def layout(frame, request):
    required = {"profile", "mode", "net_charge", "atom_types", "components"}
    if (
        set(request) != required
        or request["profile"] != PROFILE
        or request["mode"] not in ("direct", "project", "project_body")
    ):
        fail("E_PROFILE", "This exporter supports direct and projected fixed charges only")
    if set(frame.keys()) != {"atoms"} or "lammps_coeffs_text" in frame.meta:
        fail("E_NATIVE", "Expected an isolated atom_style charge fixture without coefficients")
    a = frame["atoms"]
    if set(a.keys()) != {"id", "type_id", "mass", "x", "y", "z", "charge"}:
        fail("E_NATIVE", "Unsupported or missing atom columns")
    rows = {int(v): i for i, v in enumerate(a["id"])}
    if not rows or len(rows) != len(a["id"]) or min(rows) < 1:
        fail("E_MAP", "Atom IDs must be unique positive integers")
    if not np.isfinite(np.column_stack([a[k] for k in a.keys()])).all() or min(a["mass"]) <= 0:
        fail("E_DATA", "Invalid initial data")
    table = request["atom_types"]
    if (
        not isinstance(table, dict)
        or set(table) != {str(t) for t in a["type_id"]}
        or any(type(v) is not int for v in table.values())
    ):
        fail("E_TYPES", "Declare an atomic number for every type")
    if type(request["net_charge"]) is not int or not isinstance(request["components"], list):
        fail("E_MAP", "Invalid system charge or components")
    groups = {}
    parsed = {}
    type_id = np.asarray(a["type_id"])
    found = set()
    names = set()
    net = 0
    for item in request["components"]:
        if set(item) != {"name", "smiles", "ids"}:
            fail("E_MAP", "Each instance needs name, mapped smiles and engine IDs")
        name, ids = item["name"], item["ids"]
        if not isinstance(name, str) or not name or name in names:
            fail("E_MAP", "Duplicated or invalid instance name")
        names.add(name)
        smiles = item["smiles"]
        if not isinstance(smiles, str) or not smiles:
            fail("E_CHEMISTRY", "Expected explicit atom-mapped SMILES")
        if smiles not in parsed:
            try:
                mol = mapped_mol(smiles)
            except ValueError as error:
                fail("E_CHEMISTRY", str(error))
            elements = [atom["atomic_number"] for atom in mol.atoms]
            canonical = mp.io.smiles.write_smiles(
                mol, canonical=True, hydrogens="organic_subset", include_stereo=True
            )
            parsed[smiles] = (mol, canonical, elements, chemistry.net_charge(mol))
        mol, key, z, formal = parsed[smiles]
        n = len(z)
        if (
            not isinstance(ids, list)
            or len(ids) != n
            or any(type(k) is not int for k in ids)
            or len(set(ids)) != n
            or set(ids) & found
            or not set(ids) <= rows.keys()
        ):
            fail("E_MAP", "Atom mapping must be a bijection")
        found.update(ids)
        if any(table[str(type_id[rows[k]])] != v for k, v in zip(ids, z, strict=True)):
            fail("E_MAP", "Element and atom type disagree")
        groups.setdefault(key, []).append((name, ids, mol, z))
        net += formal
    if found != rows.keys():
        fail("E_MAP", "System contains unmapped atoms")
    if net != request["net_charge"]:
        fail("E_NET", "Component and system formal charges disagree")
    return rows, groups


def assign(frame, request, model):
    return apply_templates(frame, request, model, *layout(frame, request))


def apply_templates(frame, request, model, rows, groups, *, prepare=None):
    a = frame["atoms"]
    positions = np.column_stack([a[k] for k in "xyz"])
    q = np.empty(len(rows), dtype=float)
    bindings = {}
    templates = []
    instances = []
    ordered = sorted(groups.items())
    prepared = {}
    if prepare is not None:
        for key, items in ordered:
            _, _, mol, z = min(items, key=lambda item: item[0])
            prepared[key] = graph(z, features(mol))
        prepare(list(prepared.values()))
    for key, items in ordered:
        # Explicit stable reference choice, invariant to request and engine row order.
        reference, ids, mol, z = min(items, key=lambda item: item[0])
        x = torch.tensor(positions[[rows[k] for k in ids]], dtype=torch.float64)
        g = prepared[key] if prepare is not None else graph(z, features(mol))
        charges, residuals = predict(model, g, x, request["mode"])
        values = charges.numpy()
        index = len(templates)
        templates.append(
            dict(
                template=index,
                canonical=key,
                reference=reference,
                reference_ids=ids,
                reference_xyz=x.tolist(),
                equivalent=g["equivalent"].tolist(),
                net=chemistry.net_charge(mol),
                q=values.tolist(),
                projection_residual=residuals,
            )
        )
        matches = {mol: tuple(range(len(z)))}
        for name, engine_ids, other, _ in items:
            if other not in matches:
                match = chemistry.correspondence(mol, other)
                if sorted(match) != list(range(len(z))):
                    fail("E_MAP", "Template match failed")
                matches[other] = match
            match = matches[other]
            ids_for_template = [engine_ids[k] for k in match]
            for j, k in enumerate(ids_for_template):
                q[rows[k]] = values[j]
                bindings[str(k)] = dict(
                    instance=name, template=index, site=j, input_map=match[j] + 1
                )
            mapped = q[[rows[k] for k in engine_ids]]
            if abs(mapped.sum() - chemistry.net_charge(other)) > 1e-10:
                fail("E_NET", "Lost charge in a component")
            instances.append(dict(name=name, template=index, ids=ids_for_template))
    if not np.isfinite(q).all() or abs(q.sum() - request["net_charge"]) > 1e-10 * max(
        1, len(instances)
    ):
        fail("E_NET", "Lost charge in system")
    return q, dict(templates=templates, instances=instances, atoms=bindings)


def native_input(cutoff):
    return f"""# Nonperiodic static Coulomb component only
units real
atom_style charge
boundary f f f
read_data system.data
pair_style coul/cut {cutoff:.17g}
pair_coeff * *
thermo_style custom step pe
run 0
print "$(pe:%.17g)" file energy
write_dump all custom force id fx fy fz modify sort id format float %.17g
"""


def export(source, request_file, checkpoint, destination):
    if destination.exists():
        raise FileExistsError(destination)
    req = read_json(request_file)
    frame = mp.io.read_lammps_data(source, atom_style="charge")
    model, arm = load_model(checkpoint)
    q, mapping = assign(frame, req, model)
    a = frame["atoms"]
    old = np.array(a["charge"], copy=True)
    a["charge"] = q
    raw = bytearray()
    mp.io.write_lammps_data(raw, frame, atom_style="charge")
    back = mp.io.read_lammps_data(bytes(raw))
    for k in a.keys():
        if not np.array_equal(back["atoms"][k], a[k]):
            fail("E_IO", f"Round trip changed {k}")
    if (
        frame.box is None
        or back.box is None
        or not np.array_equal(frame.box.matrix, back.box.matrix)
        or not np.array_equal(frame.box.origin, back.box.origin)
    ):
        fail("E_IO", "Missing or changed box")
    x = np.column_stack([a[k] for k in "xyz"])
    cutoff = float(mp.op.vector_lengths(np.ptp(x, axis=0))) + 2.0
    order = np.argsort(a["id"])
    lines = ["id\tq_before_e\tq_after_e\n"]
    include = ["# Use after read_data with identical atom IDs and real units.\n"]
    for i in order:
        atom = int(a["id"][i])
        lines.append(f"{atom}\t{old[i]:.17g}\t{q[i]:.17g}\n")
        include.append(f"set atom {atom} charge {q[i]:.17g}\n")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)
        (folder / "system.data").write_bytes(raw)
        (folder / "charges.tsv").write_text("".join(lines))
        (folder / "charges.in").write_text("".join(include))
        (folder / "in.static").write_text(native_input(cutoff))
        save_json(mapping, folder / "mapping.json")
        save_json(
            dict(
                profile=PROFILE,
                arm=arm,
                mode=req["mode"],
                inputs=dict(source=sha(source), request=sha(request_file), model=sha(checkpoint)),
                files={p.name: sha(p) for p in sorted(folder.iterdir())},
                style="coul/cut",
                units="real",
                boundary="f f f",
                cutoff=cutoff,
                net=float(q.sum()),
                molecules=len(mapping["instances"]),
                inferences=len(mapping["templates"]),
                scope="static Coulomb component only, all pairs, no bonds or exclusions",
            ),
            folder / "manifest.json",
        )
        os.rename(folder, destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "request", "checkpoint", "destination"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    export(args.source, args.request, args.checkpoint, args.destination)
