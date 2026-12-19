"""Render existing physical tables with a continuous THREE frame in the new exporter."""

from __future__ import annotations

from dataclasses import replace

import molpy as mp
import torch

import axes
from field_response import common as c
from graph_frame import convert
from native_rank import frames
from permanent_export import coordinates, tables
from permanent_export import render as base
from pyramidal import atoms, rigid
from three_axis import moments

TAG = "multipole-mnx-three-c2"


def bind(top, request):
    # Only the frame degeneracy check changes. The three reference bonds,
    # atom maps, elements and all distance restrictions are still verified.
    templates = {
        k: replace(t, recipe=moments.stable_recipe(t.recipe)) for k, t in top.templates.items()
    }
    return coordinates.bind(replace(top, templates=templates), request)


def references(row):
    ids = moments.members(row)
    if ids:
        adj = frames.neighbors(row)
        for i in ids:
            _, a, b, d = row["recipe"][i]
            c.require(
                len({a, b, d}) == 3
                and adj[i] == {a, b, d}
                and row["z"][a] == row["z"][b] == row["z"][d],
                "THREE requires three bonded, matching references",
            )
    return ids


def normal(row):
    return dict(row, recipe=moments.stable_recipe(row["recipe"])) if references(row) else row


def project(row, x):
    if not references(row):
        return rigid.place(row, x)
    mu, theta = moments.lab(row, torch.from_numpy(x))
    adj = frames.neighbors(row)
    local = [
        frames.choose(x, adj, i, m, t)
        for i, (m, t) in enumerate(zip(mu.numpy(), theta.numpy(), strict=True))
    ]
    return dict(z=row["z"], bonds=row["bonds"], q=row["q"], frames=local)


def patch(text, rows, positions):
    # The underlying writer emits a normal frame for each new site. Reuse
    # its tested tensor layout and restore the axial scale in the z slot.
    doc = mp.io.lammps.TinkerMultipoles.read(mp.io.Text(text))
    n_types = sum(len(row["z"]) for row in rows)
    c.require(doc.type_ids == list(range(1, n_types + 1)), "Unexpected type order")
    offset = 1
    sites = []
    for row, x in zip(rows, positions, strict=True):
        n = len(row["z"])
        t = dict(
            normal(row),
            tinker=list(range(offset, offset + n)),
            coeff=[v + [0.0] * (5 - len(v)) for v in row["coeff"]],
        )
        for i in references(row):
            code = t["recipe"][i]
            c.require(code[0] == axes.NORMAL, "Changed THREE index")
            f = convert.rule(t, i, x)
            original = convert.frame_moment(t, i, f)
            c.require(doc[original.type_id] == original, "Wrong tensor location")
            f["axis"] = "mnx-three-c2"
            f["mu"][2] = row["coeff"][i][1]
            doc.replace(convert.frame_moment(t, i, f))
            sites.append(i + offset)
        offset += n
    c.require(
        n_types == offset - 1
        and sites
        and len(sites) == sum(doc[j].keyword == TAG for j in doc.type_ids),
        "Missing THREE frames",
    )
    raw = bytearray()
    doc.write(raw)
    return raw.decode("utf-8")


def native(top, rows, positions, engine):
    if not any(moments.members(row) for row in rows):
        return base.native(top, rows, positions, engine)
    stable = [normal(t) for t in rows]
    files = base.native(top, stable, positions, "graph")
    if engine == "graph":
        files["system.prm"] = patch(files["system.prm"], rows, positions)
    elif engine == "stock":
        local = {
            str(i): project(row, x)
            for i, (row, x) in enumerate(zip(rows, positions, strict=True), 1)
        }
        files["system.prm"] = atoms.permanent(local)
    else:
        raise ValueError("Choose stock or graph")
    return files


def render(dest, top, data, structure, engine, token):
    tables.validate(top, data)
    index, positions = bind(top, structure)
    rows = [data["tables"][v["graph"]] for v in index]
    ids = [
        inst["map_to_lammps_id"][i]
        for inst, row in zip(index, rows, strict=True)
        for i in references(row)
    ]
    if not ids:
        return base.render(dest, top, data, structure, engine, token)
    files = native(top, rows, positions, engine)
    hashes = {}
    for name, text in files.items():
        with (dest / name).open("x") as f:
            f.write(text)
        hashes[name] = c.digest(dest / name)
    report = dict(
        parameters=token,
        files=hashes,
        instances=index,
        settings=top.flags,
        engine=engine,
        requires_extension=engine == "graph",
        native_scope="nonperiodic intermolecular permanent electrostatics only",
        forces="internal graph derivatives"
        if engine == "graph"
        else "rigid force and torque only",
        frame_rule=TAG,
        frame_spec=moments.SPEC,
        three_atom_ids=ids,
        steps=0,
        network_calls_per_step=0,
        production=False,
    )
    c.save(dest / "deck.json", report)
    return report
