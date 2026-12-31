"""Offline fixed charges by explicit graph and atom IDs. No geometry or MD installation required."""

from __future__ import annotations

import math
import re
import shutil

import molpy as mp
import torch

import chemistry
from chemistry import features, mapped_mol
from medium.batch import infer
from medium.shards import load
from packed import sha
from predict import graph
from train import save_json

PROFILE = "lammps-real-fixed-table-v1"


def parse(spec):
    flags = spec.get("electrostatics") if isinstance(spec, dict) else None
    if (
        not isinstance(flags, dict)
        or set(spec) != {"profile", "electrostatics", "templates", "net_charge"}
        or spec["profile"] != PROFILE
        or flags != {"permanent_rank": 0, "polarization": False, "penetration": False}
        or type(flags["permanent_rank"]) is not int
        or flags["polarization"] is not False
        or flags["penetration"] is not False
        or type(spec["net_charge"]) is not int
        or not isinstance(spec["templates"], list)
        or not spec["templates"]
    ):
        raise ValueError("Expected a fixed charge table, templates and integer net charge")
    groups = {}
    found = set()
    seen = set()
    charge = 0
    elements = set()
    for t in spec["templates"]:
        if not isinstance(t, dict) or set(t) != {"name", "smiles", "ids"}:
            raise ValueError("Declare a mapped SMILES and atom ID rows for each template")
        name, smiles, rows = t["name"], t["smiles"], t["ids"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_+.-]+", name) or name in seen:
            raise ValueError("Invalid or duplicate template name")
        seen.add(name)
        if not isinstance(smiles, str) or not smiles or re.search(r"\s", smiles):
            raise ValueError("Use an explicit atom-mapped SMILES without a title")
        mol = mapped_mol(smiles)
        if any(a.get("isotope", 0) for a in mol.atoms):
            raise ValueError("Isotopic labels are outside this charge model")
        if not isinstance(rows, list) or not rows:
            raise ValueError("No copies for a template")
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != mol.n_atoms
                or any(type(k) is not int or k <= 0 for k in row)
                or len(set(row)) != len(row)
                or not found.isdisjoint(row)
            ):
                raise ValueError("Each atom ID must appear exactly once")
            found.update(row)
        key = mp.io.smiles.write_smiles(
            mol, canonical=True, hydrogens="organic_subset", include_stereo=True
        )
        groups.setdefault(key, []).append((name, mol, rows))
        elements.update(a["atomic_number"] for a in mol.atoms)
        charge += chemistry.net_charge(mol) * len(rows)
    if max(found) != len(found):
        raise ValueError("Use contiguous atom IDs from one to the system atom count")
    if charge != spec["net_charge"]:
        raise ValueError("Declared net charge differs from the mapped components")
    return sorted(elements), {k: sorted(v, key=lambda r: r[0]) for k, v in sorted(groups.items())}


def task(model):
    if model == "b8m":
        return "effective"
    if model == "b8m-physical":
        return "point"
    raise ValueError("Unexpected charge model")


def selection(spec, model):
    return parse(spec)[0], task(model)


def graph_for(mol):
    return graph([a["atomic_number"] for a in mol.atoms], features(mol))


def reorder(reference, mol, charges):
    match = chemistry.correspondence(reference, mol)
    if sorted(match) != list(range(mol.n_atoms)) or len(match) != len(charges):
        raise ValueError("Inconsistent molecular graph mapping")
    values = [0.0] * len(charges)
    for site, other in enumerate(match):
        a, b = reference.atoms[site], mol.atoms[other]
        if (a["atomic_number"], a.get("formal_charge", 0)) != (
            b["atomic_number"],
            b.get("formal_charge", 0),
        ):
            raise ValueError("Site identity changed after matching")
        values[other] = charges[site]
    if (
        not all(math.isfinite(v) for v in values)
        or abs(math.fsum(values) - chemistry.net_charge(mol)) > 1e-10
    ):
        raise ValueError("Invalid molecular charge")
    return values


@torch.inference_mode()
def rows_for(net, groups):
    arms = list(groups.items())
    graphs = [graph_for(entries[0][1]) for _, entries in arms]
    tables = []
    passes = 0
    for _, block in infer(net, graphs):
        passes += 1
        tables.extend(block)
    rows = []
    templates = {}
    copies = 0
    for (key, entries), data in zip(arms, tables, strict=True):
        q = data["effective"] if net.profile == "effective" else data["physical"]["charge"]
        for name, mol, instances in entries:
            charges = reorder(entries[0][1], mol, q.tolist())
            z = [a["atomic_number"] for a in mol.atoms]
            templates[name] = dict(
                canonical=key,
                z=z,
                q_e=charges,
                formal=chemistry.net_charge(mol),
                molecules=len(instances),
            )
            for copy, ids in enumerate(instances, 1):
                copies += 1
                rows.extend(
                    (atom, z[j], charges[j], name, copy, j + 1) for j, atom in enumerate(ids)
                )
    return sorted(rows), templates, copies, passes


def emit(request, spec, folder, output, model, stamp):
    elements, groups = parse(spec)
    net, report = load(folder, elements, task(model), expected_hash=stamp)
    return write_table(request, spec, output, net, groups, report)


def write_table(request, spec, output, net, groups, report):
    """Write the same mapped, checked static-table files for a loaded readout."""
    rows, templates, copies, passes = rows_for(net, groups)
    net_e = math.fsum(r[2] for r in rows)
    if abs(net_e - spec["net_charge"]) > 1e-10 * copies:
        raise ValueError("Net charge mismatch")
    output.mkdir(parents=True)
    shutil.copyfile(request, output / "request.json")
    save_json(templates, output / "templates.json")
    with (output / "charges.tsv").open("w") as table, (output / "charges.in").open("w") as include:
        table.write("id\tatomic_number\tq_e\ttemplate\tcopy\tmap\n")
        include.write(
            "# Include after read_data for this exact topology and atom ID map. Units real.\n"
        )
        include.write(f'if "$(count(all)) != {len(rows)}" then "quit 1"\n')
        for atom, z, q, name, n, site in rows:
            table.write(f"{atom}\t{z}\t{q:.17g}\t{name}\t{n}\t{site}\n")
            include.write(f"set atom {atom} charge {q:.17g}\n")
    record = dict(
        engine_files={"charges.in": sha(output / "charges.in")},
        atoms=len(rows),
        molecules=copies,
        inferences=len(groups),
        inference_batches=passes,
        atom_ids="one-based contiguous",
        charge_sum=net_e,
        subnetwork=report,
        table=sha(output / "charges.tsv"),
        templates=sha(output / "templates.json"),
    )
    save_json(record, output / "manifest.json")
    return record
