"""Export a frozen 31B static site table or a finite gas-phase LAMMPS single point."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_rank import export as native
from native_release import finite
from native_tables import inference
from native_tables.export import request
from native_tables.schema import check_molecule
from nonbonded.identity import digest, save
from nonbonded.pair_export import INNER, NATIVE, geometry
from static_cloud import lookup


def coordinates(groups):
    if not isinstance(groups, list) or len(groups) < 2:
        raise ValueError("Need at least two molecules")
    items = {}
    for i, group in enumerate(groups):
        if not isinstance(group, dict) or set(group) != {"smiles", "xyz"}:
            raise ValueError("Use a mapped molecule and its coordinates")
        s = group["smiles"]
        n = len(lookup.graph(s)["z"])
        if n > 2:
            x = check_molecule(s, [group["xyz"]], single_point=True)
        else:
            # No rigid-body integrator is used for a diatomic single point.
            data = group["xyz"]
            if (
                not isinstance(data, list)
                or len(data) != 2
                or any(
                    not isinstance(v, list)
                    or len(v) != 3
                    or any(type(q) not in (int, float) for q in v)
                    for v in data
                )
            ):
                raise ValueError("Need two three-dimensional positions")
            x = np.asarray([data], float)
            if (
                not 0.55
                <= mp.Box(mp.core.Cell.undefined()).bond_lengths(x[0], [(0, 1)])[0]
                <= 2.8
            ):
                raise ValueError("Unexpected diatomic bond length")
        name = ("left", "right")[i] if len(groups) == 2 else f"m{i + 1:05d}"
        items[name] = (s, x)
    finite.check_distances(np.concatenate([v[0] for _, v in items.values()]), finite.GAS_TAPER)
    return items


def decode(req):
    if not isinstance(req, dict):
        raise ValueError("Supply a graph list or a finite single point")
    if set(req) == {"graphs"}:
        smiles = req["graphs"]
        if (
            not isinstance(smiles, list)
            or not smiles
            or not all(isinstance(s, str) for s in smiles)
        ):
            raise ValueError("Supply a nonempty list of mapped SMILES")
        items = None
    elif set(req) == {"molecules", "steps"} and type(req["steps"]) is int and req["steps"] == 0:
        items = coordinates(req["molecules"])
        smiles = [s for s, _ in items.values()]
    else:
        raise ValueError("31B supports only a graph list or a static single point with steps=0")
    info = [lookup.graph(s) for s in dict.fromkeys(smiles)]
    elements = sorted({z for g in info for z in g["z"]})
    return elements, smiles, items


def publish_table(dest, tables, smiles):
    names = {s: i for i, s in enumerate(tables, 1)}
    text = ["graph\tmap\tZ\tq_e\tcore_e\tpopulation\texponent_Ainv"]
    for s, row in tables.items():
        for i, (z, q, c, k) in enumerate(
            zip(row["z"], row["q"], row["core"], row["grid"], strict=True), 1
        ):
            text.append(f"{names[s]}\t{i}\t{z}\t{q:.17g}\t{c:.17g}\t{c - q:.17g}\t{k:.17g}")
    (dest / "sites.tsv").write_text("\n".join(text) + "\n")
    return save(
        dest / "sites.json",
        dict(
            base=lookup.selection.R1,
            release=lookup.SIGNED,
            molecules=list(tables.values()),
            index=[names[s] for s in smiles],
            units=dict(q="e", core="e", grid="1/angstrom"),
            sites=digest(dest / "sites.tsv"),
        ),
    )


def point(dest, items, tables):
    assigned = {k: tables[s] for k, (s, _) in items.items()}
    x = np.concatenate([v[0] for _, v in items.values()])
    finite.check_distances(x, finite.GAS_TAPER)
    req = dict(
        molecules=[dict(smiles=s, xyz=p[0].tolist()) for s, p in items.values()],
        profile="gas14",
        steps=0,
        **lookup.SETTINGS,
    )
    coeff, curves = finite.write_curves(
        dest, native.radial(assigned), False, taper=finite.GAS_TAPER, cut=finite.GAS_CUT
    )
    (dest / "system.data").write_text(
        geometry(assigned, x, False, names=tuple(assigned)).replace(
            "Rigid dimer", "Static electrostatics"
        )
    )
    (dest / "system.in").write_text(native.program(req, coeff))
    files = {k: digest(dest / k) for k in ("system.data", "system.in", "system.table")}
    params = save(
        dest / "parameters.json",
        dict(
            base=lookup.selection.R1,
            cloud_release=lookup.SIGNED,
            molecules=assigned,
            initial=x.tolist(),
            profile="gas14",
            settings=lookup.SETTINGS,
            units=["angstrom", "e", "kcal/mol"],
        ),
    )
    deck = save(
        dest / "deck.json",
        dict(
            parameters=params,
            files=files,
            steps=0,
            network_calls_per_step=0,
            amoeba=False,
            profile="gas14",
            minimum=INNER,
            pairs=len(coeff),
            curves=len(curves),
            taper=finite.GAS_TAPER,
            cut=finite.GAS_CUT,
            native_grid=NATIVE,
        ),
    )
    return dict(request=save(dest / "request.json", req), deck=deck, profile="gas14")


def render(dest, req, items, smiles, loaded, plan):
    dest.mkdir()
    tables = lookup.evaluate(smiles, loaded)
    extra = point(dest, items, tables) if items else {}
    report = dict(
        plan,
        **extra,
        graphs=len(tables),
        copies=len(smiles),
        graph_calls_per_step=0,
        source=save(dest / "input.json", req),
        table=publish_table(dest, tables, smiles),
    )
    save(dest / "inference.json", report)
    return report


def execute(root, req, destination=None, *, slice_only=False):
    elements, smiles, items = decode(req)
    info = lookup.plan(root, elements)
    if destination is None:
        return info
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        target = Path(temp) / "cloud"
        if slice_only:
            inference.copy_selection(root, target, info)
        else:
            info = render(target, req, items, smiles, lookup.load(root, info), info)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        target.rename(dest)
    return info


def main(argv=None, default=Path("weights")):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=default)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--slice", type=Path)
    mode.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    report = execute(
        a.weights, request(a.request), a.out or a.slice, slice_only=a.slice is not None
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
