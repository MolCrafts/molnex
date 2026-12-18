"""Package a MolPy LAMMPS input deck with frozen, per-template charge tables.

An entry in a template catalogue declares the chemistry of all matching
copies. No chemistry or stereochemistry is guessed from force-field types.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import molpy as mp
import torch

from export_lammps import fail
from overlay import FULL_PROFILE, overlay
from packed import sha
from train import read_json, save_json


def fixed_charge_request(request):
    """Validate an optional explicit choice of the native electrostatic terms.

    Projected charges can still use higher moments during preparation. A
    direct request skips those heads at preparation time as well.
    """
    if not isinstance(request, dict) or request.get("profile") != FULL_PROFILE:
        fail("E_PROFILE", "Expected a full-style LAMMPS charge request")
    selected = request.copy()
    if "interactions" not in selected and "electrostatics" not in selected:
        return selected
    if selected.pop("interactions", None) != ["electrostatics"]:
        fail("E_INTERACTIONS", "Only electrostatics can be replaced by this network")
    spec = selected.pop("electrostatics", None)
    if (
        not isinstance(spec, dict)
        or set(spec) != {"permanent_rank", "penetration", "polarization"}
        or type(spec["permanent_rank"]) is not int
        or spec["permanent_rank"] != 0
        or spec["penetration"] is not False
        or spec["polarization"] is not False
    ):
        fail(
            "E_ELECTROSTATICS",
            "Native export supports only rank 0 with penetration and polarization off",
        )
    return selected


def expand(raw, request):
    """Match copies with the same ordered types, connectivity and net charge."""
    keys = {"profile", "mode", "net_charge", "atom_types", "templates"}
    if set(request) != keys or request["profile"] != FULL_PROFILE:
        fail("E_PROFILE", "Expected full-style templates or an explicit components list")
    topology = mp.io.read_lammps_data(raw, atom_style="full")
    if "bonds" not in topology.keys() or "mol_id" not in topology["atoms"].keys():
        fail("E_NATIVE", "Template matching requires molecule IDs and bonds")
    a = topology["atoms"]
    b = topology["bonds"]
    ids = [int(i) for i in a["id"]]
    numbers = [int(i) for i in a["mol_id"]]
    if not ids or len(set(ids)) != len(ids) or min(ids) < 1 or min(numbers) < 1:
        fail("E_MAP", "Expected unique positive IDs and positive molecule numbers")
    row = {u: i for i, u in enumerate(ids)}
    groups = defaultdict(list)
    for m, k in zip(numbers, ids, strict=True):
        groups[m].append(k)
    edges = defaultdict(list)
    for i, j in zip(b["atomi"], b["atomj"], strict=True):
        if numbers[i] != numbers[j]:
            fail("E_BONDS", "A bond crosses molecule IDs")
        edges[numbers[i]].append((ids[i], ids[j]))
    signs = {}
    ranks = {}
    for m, keys in groups.items():
        keys.sort()
        local = {u: i for i, u in enumerate(keys)}
        ranks[m] = local
        types = tuple(int(a["type_id"][row[u]]) for u in keys)
        links = tuple(sorted(tuple(sorted((local[i], local[j]))) for i, j in edges[m]))
        charge = sum(float(a["charge"][row[u]]) for u in keys)
        if not abs(charge - round(charge)) <= 1e-4:
            fail("E_NET", f"Molecule {m} has no integral net charge")
        signs[m] = (types, links, round(charge))
    catalog = {}
    if not isinstance(request["templates"], list):
        fail("E_MAP", "Expected a list of templates")
    for spec in request["templates"]:
        if (
            set(spec) != {"name", "smiles", "reference_ids"}
            or not isinstance(spec["name"], str)
            or not spec["name"]
        ):
            fail("E_MAP", "Each template needs a name, SMILES and reference_ids")
        order = spec["reference_ids"]
        if (
            not isinstance(order, list)
            or not order
            or any(type(u) is not int or u not in row for u in order)
        ):
            fail("E_MAP", "Invalid reference IDs")
        m = numbers[row[order[0]]]
        if sorted(order) != groups[m]:
            fail("E_MAP", "Reference IDs must cover exactly one molecule")
        if signs[m] in catalog:
            fail(
                "E_AMBIGUOUS",
                "Two templates match the same ordered topology. Specify components explicitly.",
            )
        catalog[signs[m]] = (spec, m, [ranks[m][k] for k in order])
    components = []
    for m, signature in sorted(signs.items()):
        if signature not in catalog:
            fail(
                "E_TEMPLATE",
                f"Unrecognized ordered topology for molecule {m}. Provide an explicit map.",
            )
        spec, ref, order = catalog[signature]
        components.append(
            dict(
                name=f"{0 if ref == m else 1}-{spec['name']}-{m}",
                smiles=spec["smiles"],
                ids=[groups[m][i] for i in order],
            )
        )
    return dict({k: v for k, v in request.items() if k != "templates"}, components=components)


def deck_files(directory):
    files = {}
    for name in ("system.in", "system.in.init", "system.in.settings"):
        p = directory / name
        if not p.is_file():
            fail("E_NATIVE", f"Missing {name}. For standalone data files use overlay.py.")
        files[name] = p.read_bytes()

    def commands(name):
        return [
            t.split()
            for line in files[name].decode().splitlines()
            if (t := line.partition("#")[0].strip())
        ]

    header = commands("system.in.init")
    body = commands("system.in")
    settings = commands("system.in.settings")
    if (
        ["units", "real"] not in header
        or ["atom_style", "full"] not in header
        or body[:3]
        != [
            ["include", "system.in.init"],
            ["read_data", "system.data"],
            ["include", "system.in.settings"],
        ]
    ):
        fail("E_NATIVE", "Expected a MolPy real-unit full-style deck with literal includes")
    extra = header + settings + body[3:]

    def declarations(name):
        return [cmd[1:] for cmd in extra if cmd[0] == name]

    if declarations("units") != [["real"]] or declarations("atom_style") != [["full"]]:
        fail("E_NATIVE", "Conflicting units or atom style")
    pairs = declarations("pair_style")
    space = declarations("kspace_style")
    if len(pairs) != 1 or len(pairs[0]) not in (2, 3):
        fail("E_NATIVE", "Expected a single native LJ and Coulomb pair style")
    if pairs[0][0] == "lj/cut/coul/long":
        if (
            len(space) != 1
            or len(space[0]) != 2
            or space[0][0] != "ewald"
            or declarations("boundary") != [["p", "p", "p"]]
        ):
            fail("E_NATIVE", "Long-range examples require periodic Ewald")
    elif pairs[0][0] != "lj/cut/coul/cut" or space:
        fail("E_NATIVE", "Unsupported electrostatic terms in the inherited input")
    allowed = {
        "units",
        "atom_style",
        "boundary",
        "neighbor",
        "neigh_modify",
        "special_bonds",
        "pair_style",
        "pair_coeff",
        "pair_modify",
        "kspace_style",
        "dielectric",
        "bond_style",
        "bond_coeff",
        "angle_style",
        "angle_coeff",
        "dihedral_style",
        "dihedral_coeff",
        "improper_style",
        "improper_coeff",
        "velocity",
        "thermo",
        "thermo_style",
        "thermo_modify",
        "timestep",
        "fix",
        "dump",
        "dump_modify",
        "run",
    }
    for cmd in extra:
        if (
            cmd[0] not in allowed
            or (cmd[0] == "fix" and (len(cmd) != 4 or cmd[3] != "nve"))
            or (cmd[0] == "run" and (len(cmd) != 2 or not cmd[1].isdecimal()))
            or any("$" in t or "&" in t for t in cmd)
        ):
            fail(
                "E_NATIVE",
                f"Unsupported additional command {cmd[0]}. Review and use overlay.py directly.",
            )
    return files


def build(directory, request, checkpoint, destination):
    if destination.exists():
        raise FileExistsError(destination)
    scripts = deck_files(directory)
    source = directory / "system.data"
    catalogue = read_json(request)
    original = fixed_charge_request(catalogue)
    req = expand(source.read_bytes(), original) if "templates" in original else original
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)
        explicit = stage / "expanded.json"
        save_json(req, explicit)
        result = stage / "out"
        overlay(source, explicit, checkpoint, result)
        explicit.rename(result / "expanded.json")
        (result / "request.json").write_bytes(request.read_bytes())
        for name, raw in scripts.items():
            (result / name).write_bytes(raw)
        report = read_json(result / "manifest.json")
        if "interactions" in catalogue:
            report["interactions"] = catalogue["interactions"]
            report["electrostatics"] = catalogue["electrostatics"]
            report["offline_multipoles"] = report["mode"] != "direct"
        report["scope"] = (
            "Fixed charges. All other terms inherited. Native MD reads system.in and system.data."
        )
        report["inputs"]["catalogue"] = sha(request)
        report["inputs"]["deck"] = {name: sha(directory / name) for name in scripts}
        report["files"] = {
            p.name: sha(p) for p in sorted(result.iterdir()) if p.name != "manifest.json"
        }
        if any(report["inputs"]["deck"][n] != report["files"][n] for n in scripts):
            fail("E_IO", "Input deck changed")
        save_json(report, result / "manifest.json")
        os.rename(result, destination)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for item in ("directory", "request", "checkpoint", "destination"):
        p.add_argument(item, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    report = build(args.directory, args.request, args.checkpoint, args.destination)
    print(
        f"{report['molecules']} instances, "
        f"{report['inferences']} templates, net {report['net']:.12g} e"
    )
