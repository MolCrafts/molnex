"""Give each canonical monomer one conformer and a single set of effective charges."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from frozen_coulomb import PANEL
from pair_panel import digest, read, write
from splinter_prepare import TEMPLATES

import chemistry
from chemistry import mapped_mol
from conditioned.table import coordinates, infer, load_model
from export_system import B8M
from medium.charge_table import graph_for, reorder
from reference import ELEMENTS

BASELINE = "0f66f361c5743cafc3e71fad05856617140db4874cea888176d09fd59ee1a4d1"
QUESTION = "de18eb9fba544a126efc5202f4f51a732395ba71c99cadd8509a4ceb45c624e9"


def prepare(families, records, sites):
    groups = defaultdict(list)
    for family in families:
        for name, entry in sorted(sites[family].items()):
            raw = records[family][name]
            mol = mapped_mol(raw["smiles"])
            if (
                raw["z"] != entry["z"]
                or raw["smiles"] != entry["smiles"]
                or [a["atomic_number"] for a in mol.atoms] != entry["z"]
                or chemistry.net_charge(mol) != entry["net"]
            ):
                raise ValueError("Unexpected identity")
            key = mp.io.smiles.write_smiles(
                mol, canonical=True, hydrogens="organic_subset", include_stereo=True
            )
            groups[key].append((family, name, mol))
    graphs = []
    for members in groups.values():
        family, name, mol = members[0]
        x = coordinates(records[family][name]["x"], mol)
        graphs.append(dict(graph_for(mol), x=x))
    return graphs, groups


@torch.inference_mode()
def assign(model, old, records):
    observations = {}
    stats = {}
    for scope, families in (("scan", ("scan",)), ("external", ("prot", "lig"))):
        graphs, groups = prepare(families, records, old)
        if len(groups) != (13 if scope == "scan" else 319):
            raise ValueError("Changed monomer coverage")
        result, n_calls = infer(model, graphs)
        copies = 0
        err = 0.0
        drift = 0.0
        for members, graph, (q, ref) in zip(groups.values(), graphs, result, strict=True):
            family, name, mol = members[0]
            for f, k, other in members:
                plain = reorder(mol, other, ref.tolist())
                corrected = reorder(mol, other, q.tolist())
                value = old[f][k]
                err = max(err, float(abs(np.subtract(plain, value["effective"])).max()))
                both = np.array([plain, corrected])
                drift = max(drift, float(abs(both.sum(1) - value["net"]).max()))
                if not np.isfinite(both).all() or err > 1e-10 or drift > 1e-10:
                    raise ValueError("Parent charges, alias identity or net charge changed")
                observations.setdefault(f, {})[k] = dict(
                    source=[family, name], q=corrected, parent=plain, n=len(graph["z"])
                )
                copies += 1
        stats[scope] = dict(
            unique=len(graphs), batches=n_calls, entries=copies, drift=drift, parent_error=err
        )
    return observations, stats


def run(a):
    parent = read(a.root / "prior/contacts/sites.json", BASELINE)["tables"]
    records = read(a.external / "templates.json", TEMPLATES)["monomers"]
    records["scan"] = read(a.scan / "probes/panel.json", PANEL)["monomers"]
    if digest(a.root / "evidence/dimer.md") != QUESTION:
        raise ValueError("Changed secondary protocol")
    if a.check:
        for names in (("scan",), ("prot", "lig")):
            graphs, groups = prepare(names, records, parent)
            print(
                names,
                len(groups),
                sum(len(m) for m in groups.values()),
                max(len(g["z"]) for g in graphs),
            )
        return
    from conditioned.registry import RELEASE

    frozen = read(a.root / "analysis/frozen.json")
    if RELEASE != (frozen["source"], frozen["key"], frozen["step"]):
        raise ValueError("Unrecognized model")
    model, _ = load_model(a.weights, ELEMENTS, B8M, *RELEASE)
    sites, stats = assign(model, parent, records)
    path = a.root / "dimers/sites.json"
    path.parent.mkdir(exist_ok=True)
    write(
        path,
        dict(
            tables=sites,
            parent=BASELINE,
            question=QUESTION,
            source=frozen["source"],
            templates=TEMPLATES,
            scan=PANEL,
            groups=stats,
            code=digest(Path(__file__)),
        ),
    )
    print(stats, digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "scan", "external", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
