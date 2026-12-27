"""Generate GAFF2 Lennard-Jones rows from mapped molecular graphs in MolPy."""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

import molpy as mp
import numpy as np
from splinter_prepare import TEMPLATES, digest, load, save

import chemistry
from nonbonded.identity import adj


@cache
def pair_parameters():
    """Read the compiled nonbonded rows without requiring bonded estimates."""
    field = mp.ff.typifier.GaffTypifier(parameter_set="gaff2").source_forcefield()
    pairs = field.get_types("pair")
    data = {p.name: (p.params["sigma"], p.params["epsilon"]) for p in pairs}
    if len(data) != len(pairs) or not data or not np.isfinite(list(data.values())).all():
        raise ValueError("Invalid GAFF2 pair table")
    return data


def assign(row):
    """Bind the typed rows to the original atom maps, charge, graph and coordinates."""
    mol = chemistry.mapped_mol(row["smiles"])
    numbers = chemistry.numbers(mol)
    if numbers != row["z"] or chemistry.net_charge(mol) != row["net"]:
        raise ValueError("Wrong elements or formal charge")
    if "symbols" in row and [mp.Element.by_number(z).symbol for z in numbers] != row["symbols"]:
        raise ValueError("Wrong element order")
    edges = adj(mol.topology().bonds())
    if edges != adj(row["pairs"] if "pairs" in row else row["bonds"]):
        raise ValueError("Changed topology")
    xyz = np.asarray(row["x"], dtype=float)
    if xyz.shape != (mol.n_atoms, 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid GAFF2 coordinates")
    mol.coords = np.ascontiguousarray(xyz)
    if mol.n_atoms == 1:
        typing = mp.ff.typifier.JoungCheathamTypifier(water_model="tip3p")
        typed = typing.typify(mol)
        params = {
            t.name: (t.params["sigma"], t.params["epsilon"])
            for t in typing.forcefield().get_types("pair")
        }
        extra = dict(auxiliary="Joung-Cheatham/TIP3P")
    else:
        typed = mp.ff.typifier.AtdTypifier(parameter_set="gaff2").typify(mol)
        params = pair_parameters()
        extra = {}
    if (
        chemistry.numbers(typed) != numbers
        or adj(typed.topology().bonds()) != edges
        or not np.array_equal(typed.coords, xyz)
    ):
        raise ValueError("GAFF2 typing changed the atoms or coordinates")
    labels = [a["type"] for a in typed.atoms]
    if any(s not in params for s in labels):
        raise ValueError("Missing GAFF2 pair row")
    return dict(
        types=labels,
        sigma=[params[s][0] for s in labels],
        epsilon=[params[s][1] for s in labels],
        **extra,
    )


def generate(base):
    source = load(base / "templates.json", TEMPLATES)["monomers"]
    result = {
        group + "/" + name: assign(row)
        for group, mols in sorted(source.items())
        for name, row in sorted(mols.items())
        if not row["single"]
    }
    if len(result) != 333:
        raise ValueError("Incomplete SPLINTER parameterization")
    return dict(
        molpy=mp.__version__,
        parameter_set="gaff2",
        templates=TEMPLATES,
        program=digest(Path(__file__)),
        tables=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("base", type=Path)
    args = cli.parse_args()
    output = args.root / "records/gaff-molpy.json"
    payload = generate(args.base)
    save(payload, output)
    print(len(payload["tables"]), digest(output))
