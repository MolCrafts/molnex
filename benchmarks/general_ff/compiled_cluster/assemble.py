"""Emit a fixed cluster, including type-pair corrections and one global mutual solve."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from compiled_cluster import local_frames, mapping
from native_rank import export
from native_release import finite
from nonbonded import pair_export
from nonbonded.identity import digest, save
from rank_cluster import export as cluster
from split_readout import curves, routed, sliced
from split_readout.kernel import checked

PROFILE = "gas16"
ROUTE = "75198d47a168e5de8f4147cc8c068189dfb9025375545d27f70355ae233a5a63"
SLICE = "d0d7acacdcbb495846a08fefe4da5719408206a5fc7f583602c8ab8cf1e4773c"


def site_parameters(request, gen):
    checked(
        digest(routed.__file__) == ROUTE
        and digest(sliced.__file__) == SLICE
        and gen.config == request.arm
        and gen.graphs.elements == request.elements
        and gen.graphs.enabled == (request.arm,),
        "Incompatible network subset",
    )
    graph = gen.graphs
    checked(not graph.cache, "Use a fresh graph cache for each exported system")
    states = {s: graph.state(s) for s in request.templates}
    checked(tuple(graph.cache) == request.templates, "Missing graph predictions")
    if request.arm == "J":
        checked(
            not graph.matrices and "60A/manifest.json" not in graph.files,
            "Short-range files in a field-only request",
        )
        tables = {
            name: pair_export.common_row(states[s][0][0], False, dinitrogen=True)
            for name, (s, _) in request.items.items()
        }
    else:
        checked(set(graph.matrices) == {gen.mode}, "Unrequested short-range channel")
        tables = routed.export.specialize(
            request.items,
            {s: r[0] for s, r in states.items()},
            gen.mode,
            graph.matrices[gen.mode],
            graph.projection,
            False,
            dinitrogen=True,
        )
    for name, (s, _) in request.items.items():
        t = tables[name]
        t.update(states[s][1])
        checked(
            ("alpha" in t) == (request.arm == "P")
            and ("abcd" in t) == (request.arm != "J")
            and t["net"] == 0
            and abs(sum(t["q"])) < 1e-8,
            "Unexpected physical term or charge",
        )
    local_frames.assign(tables, request.items)
    features = []
    for s in request.templates:
        state, _, h = states[s]
        features.append(
            routed.encode(state[0]["z"], state[0]["q"], h, request.elements, gen.reduced)
        )
    pairs = {}
    for i, j in request.pairs:
        w = routed.pair(features[i], features[j], gen.reduced["parameters"], request.arm)
        if i == j:
            np.testing.assert_allclose(w, w.swapaxes(0, 1), rtol=0, atol=1e-12)
        checked(
            np.isfinite(w).all() and w.shape[-1] == (1 if request.arm == "J" else 2),
            "Bad coefficient block",
        )
        pairs[(i, j)] = w
    return tables, pairs


def block(pairs, tag, reverse):
    w = pairs[tag]
    return w.swapaxes(0, 1) if reverse else w


def write(folder, request, tables, pairs):
    """Every intermolecular atom pair receives exactly one radial table."""
    taper, cut = finite.GAS_WINDOWS[PROFILE]
    radial = list(export.radial(tables).values())
    lines = []
    catalog = {}
    assignments = []
    with (folder / "system.table").open("x") as f:
        f.write("# UNITS: real  COMMENT: static split readout on an isolated gas16 cluster\n")
        for a, b, tag, reverse in request.blocks():
            local = block(pairs, tag, reverse).sum(-1)
            na, nb = len(radial[a]["z"]), len(radial[b]["z"])
            checked(local.shape == (na, nb, 4), "Incompatible order of site-pair axes")
            assignments.append(dict(bodies=[a, b], template=list(tag), transpose=reverse))
            for i, j in np.ndindex((na, nb)):
                x, y = (radial[a], i), (radial[b], j)
                aa, bb = finite.pair(x, y), finite.pair(y, x)
                # Canonicalize only the symmetric radial arguments. Type IDs
                # still refer to the actual molecules in the engine data file.
                if tuple(aa) > tuple(bb):
                    aa, bb = bb, aa
                key = (*aa, *bb, *local[i, j])
                if key not in catalog:
                    name = f"C{len(catalog)}"
                    count = pair_export.emit_curve(
                        f,
                        name,
                        np.r_[aa, local[i, j]],
                        bb,
                        finite.ELECTRIC,
                        taper=taper,
                        cut=cut,
                        evaluate=curves.adjusted,
                        refine_first=True,
                    )
                    catalog[key] = (name, count)
                l, r = request.offsets[a] + i + 1, request.offsets[b] + j + 1
                lines.append(f"pair_coeff {l} {r} table system.table {catalog[key][0]}")
    n = request.offsets[-1]
    count = (n * n - sum(len(t["z"]) ** 2 for t in radial)) // 2
    checked(
        len(lines) == count and len(assignments) == request.plan()["molecule_pairs"],
        "Wrong intermolecular coverage",
    )
    return lines, assignments, len(catalog)


def emit(folder, req, request, gen, stamp):
    checked(
        not any(folder.iterdir()) and len(stamp) == 64,
        "Supply a fresh export folder and subset identity",
    )
    tables, pairs = site_parameters(request, gen)
    lines, assignments, ncurves = write(folder, request, tables, pairs)
    xyz = np.concatenate([x[0] for s, x in request.items.values()])
    settings = dict(
        permanent_rank=2,
        polarization=request.arm == "P",
        penetration=True,
        short_range=gen.model,
    )
    params = dict(
        settings=settings,
        profile=PROFILE,
        molecules=tables,
        initial=xyz.tolist(),
        units=["angstrom", "e", "kcal/mol"],
        dipole_unit="e angstrom",
        quadrupole_unit="e angstrom^2",
        convention="Buckingham",
        paired=gen.info,
        templates=list(request.templates),
        mapping=request.records,
        assignments=assignments,
        coefficients=[dict(types=list(tag), values=w.tolist()) for tag, w in pairs.items()],
    )
    params["interaction"] = cluster.reference_zero(params)
    code = export.program(dict(**settings, profile=PROFILE, steps=0), lines)
    code += (
        f"variable isolated equal {params['interaction']['reference_pe']:.17g}\n"
        "variable interaction equal pe-v_isolated\n"
        'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
    )
    taper, cut = finite.GAS_WINDOWS[PROFILE]
    payload = {
        "system.data": pair_export.geometry(tables, xyz, True, names=tuple(tables)).replace(
            "Rigid dimer", "Rigid cluster"
        ),
        "system.prm": export.parameters(tables),
        "system.key": f"cutoff {cut:g}\ntaper {taper:g}\npolarization MUTUAL\n"
        "polar-iter 250\npolar-eps 1e-10\n",
        "system.in": code,
    }
    for name, text in payload.items():
        (folder / name).write_text(text)
    files = {name: digest(folder / name) for name in (*payload, "system.table")}
    rows = ["engine_id\tinput_id\tmolecule_id\tatomic_number\tq_e"]
    for j, (t, m) in enumerate(zip(tables.values(), request.records, strict=True), 1):
        checked(t["z"] == m["z"], "Element mismatch at mapping")
        for k, (i, z, q) in enumerate(
            zip(m["input_ids"], m["z"], t["q"], strict=True), m["engine_first"]
        ):
            rows.append(f"{k}\t{i}\t{j}\t{z}\t{q:.17g}")
    (folder / "sites.tsv").write_text("\n".join(rows) + "\n")
    deck = save(
        folder / "deck.json",
        dict(
            steps=0,
            files=files,
            parameters=save(folder / "parameters.json", params),
            sites=digest(folder / "sites.tsv"),
            curves=ncurves,
            pairs=len(lines),
            network_calls_per_step=0,
            taper=taper,
            cut=cut,
            amoeba=True,
        ),
    )
    record = dict(
        deck=deck,
        request=save(folder / "request.json", req),
        plan=request.plan(),
        subset=stamp,
        parents=gen.info,
        programs=dict(
            frames=local_frames.version(),
            mapping=digest(mapping.__file__),
            writer=digest(__file__),
            route=ROUTE,
            subset=SLICE,
        ),
        graph_calls=len(gen.graphs.cache),
        pair_calls=len(pairs),
        graph_calls_per_step=0,
        scope="internal isolated cluster diagnostic",
    )
    return save(folder / "inference.json", record)


def execute(request_path, weights, stamp, release, dest):
    req = json.loads(request_path.read_bytes())
    request = mapping.decode(req)
    if dest is None:
        checked(
            weights is None and stamp is None and release is None,
            "Plan without weight arguments",
        )
        return request.plan()
    checked(
        weights is not None and stamp and release and not dest.exists(),
        "Require subset, hashes and a new destination",
    )
    generator = sliced.load(weights, stamp, release, request.elements, request.arm)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "deck"
        folder.mkdir()
        token = emit(folder, req, request, generator, stamp)
        checked(not dest.exists(), "Refusing to reuse output")
        folder.rename(dest)
    return dict(output=str(dest), inference=token, plan=request.plan())


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request_path", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--dest", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--stamp")
    parser.add_argument("--release")
    args = vars(parser.parse_args())
    del args["plan"]
    print(json.dumps(execute(**args), indent=2))
