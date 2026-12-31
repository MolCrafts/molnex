"""Emit a permanent-only site table or a finite native LAMMPS single point."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from native_rank import export as native
from native_rank import frames
from native_release import finite
from native_tables import inference
from native_tables.export import request
from nonbonded.identity import digest, save
from nonbonded.pair_export import INNER, NATIVE, geometry
from rank_cluster import export as cluster
from rank_coulomb import selection


def decode(req):
    if not isinstance(req, dict) or "permanent_rank" not in req:
        raise ValueError("Supply a permanent rank and either graphs or a finite system")
    cfg = selection.settings(req["permanent_rank"])
    if set(req) == {"graphs", "permanent_rank"}:
        names = req["graphs"]
        if not isinstance(names, list) or not names or not all(isinstance(s, str) for s in names):
            raise ValueError("Provide a nonempty array of individual mapped SMILES")
        graphs = [selection.graph(s) for s in dict.fromkeys(names)]
        return sorted({z for g in graphs for z in g["z"]}), names, None
    if (
        set(req) - {"profile"} != {"permanent_rank", "molecules", "steps"}
        or type(req["steps"]) is not int
        or req["steps"] != 0
    ):
        raise ValueError(
            "This standalone electrostatic model supports only single points at steps=0"
        )
    src = dict(cfg, molecules=req["molecules"], steps=0, profile=req.get("profile", "gas16"))
    _, items, elements = cluster.decode(src)
    names = [s for s, x in items.values()]
    for s in dict.fromkeys(names):
        selection.graph(s)
    return elements, names, items


def write_table(dest, tables, names, info):
    index = {s: j for j, s in enumerate(tables, 1)}
    out = ["graph\tmap\tZ\tq_e\tcore_e\tpopulation\texponent_Ainv"]
    for s, a in tables.items():
        for i, (z, q, c, k) in enumerate(zip(a["z"], a["q"], a["core"], a["grid"], strict=True), 1):
            out.append(f"{index[s]}\t{i}\t{z}\t{q:.17g}\t{c:.17g}\t{c - q:.17g}\t{k:.17g}")
    (dest / "sites.tsv").write_text("\n".join(out) + "\n")
    return save(
        dest / "sites.json",
        dict(
            base=info["base"],
            release=info["static_readout"],
            arm=info["arm"],
            settings=info["settings"],
            molecules=list(tables.values()),
            index=[index[s] for s in names],
            sites=digest(dest / "sites.tsv"),
            units=dict(
                q="e", core="e", grid="1/angstrom", dipole="e angstrom", quadrupole="e angstrom^2"
            ),
            convention="Buckingham",
            note="Use coeff and recipe in local axes when permanent_rank is positive",
        ),
    )


def single(dest, req, items, tables, info):
    cfg = info["settings"]
    if req["steps"] != 0 or cfg != selection.settings(req["permanent_rank"]):
        raise ValueError("Static-only export")
    profile = req.get("profile", "gas16")
    options = dict(cfg, profile=profile, steps=0, molecules=req["molecules"])
    if native.selection.flags(options) != cfg:
        raise ValueError("Physical switches changed")
    x = np.concatenate([v[1][0] for v in items.values()])
    taper, cut = finite.gas_window(options)
    finite.check_distances(x, taper)
    ordered = {k: dict(tables[s]) for k, (s, _) in items.items()}
    amoeba = native.use_amoeba(cfg)
    names = ["system.data", "system.in", "system.table"]
    if amoeba:
        for k, t in ordered.items():
            t["frames"] = frames.project(t, items[k][1][0])
        (dest / "system.prm").write_text(native.parameters(ordered))
        (dest / "system.key").write_text(f"cutoff {cut:g}\ntaper {taper:g}\n")
        names.extend(["system.prm", "system.key"])
    coeff, curves = finite.write_curves(dest, native.radial(ordered), amoeba, taper=taper, cut=cut)
    params = dict(
        base=info["base"],
        static_readout=info["static_readout"],
        short_range_release=None,
        molecules=ordered,
        initial=x.tolist(),
        profile=profile,
        settings=cfg,
        arm=info["arm"],
        units=["angstrom", "e", "kcal/mol"],
        dipole_unit="e angstrom",
        quadrupole_unit="e angstrom^2",
        convention="Buckingham",
        cluster_spec=cluster.SPEC,
    )
    shift = cluster.reference_zero(params)
    params["interaction"] = shift
    (dest / "system.data").write_text(geometry(ordered, x, amoeba, names=tuple(ordered)))
    (dest / "system.in").write_text(
        native.program(options, coeff) + f"variable isolated equal {shift['reference_pe']:.17g}\n"
        "variable interaction equal pe-v_isolated\n"
        'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
    )
    stamp = save(
        dest / "deck.json",
        dict(
            parameters=save(dest / "parameters.json", params),
            files={k: digest(dest / k) for k in names},
            steps=0,
            network_calls_per_step=0,
            pairs=len(coeff),
            curves=len(curves),
            minimum=INNER,
            taper=taper,
            cut=cut,
            profile=profile,
            native_grid=NATIVE,
            amoeba=amoeba,
            cluster_spec=cluster.SPEC,
        ),
    )
    return dict(deck=stamp, interaction=shift, profile=profile, cluster_spec=cluster.SPEC)


def render(dest, req, info, loaded):
    elements, names, items = decode(req)
    if (
        not set(elements) <= set(info["elements"])
        or info["settings"] != selection.settings(req["permanent_rank"])
        or loaded[-1] != req["permanent_rank"]
    ):
        raise ValueError("Incorrect graph or rank")
    tables = selection.evaluate(names, loaded)
    dest.mkdir()
    native_request = (
        req
        if items is None
        else dict(
            info["settings"],
            profile=req.get("profile", "gas16"),
            steps=0,
            molecules=req["molecules"],
        )
    )
    out = dict(
        info,
        graphs=len(tables),
        copies=len(names),
        graph_calls_per_step=0,
        input=save(dest / "input.json", req),
        request=save(dest / "request.json", native_request),
        sites=write_table(dest, tables, names, info),
    )
    if items is not None:
        out.update(single(dest, req, items, tables, info))
    save(dest / "inference.json", out)
    return out


def execute(root, req, destination=None, *, slice_only=False):
    elements, _, _ = decode(req)
    info = selection.plan(root, elements, req["permanent_rank"])
    if destination is None:
        return info
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "compiled"
        if slice_only:
            inference.copy_selection(root, stage, info)
        else:
            info = render(stage, req, info, selection.load(root, info))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return info


def main(argv=None, default=Path("weights")):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=default)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--slice", type=Path)
    g.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    report = execute(a.weights, request(a.request), a.slice or a.output, slice_only=bool(a.slice))
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
