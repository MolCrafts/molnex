"""Separate compact-table schema for the isolated physical electrostatics experiment.

This does not represent the R1 production table. The explicit model identity stays
with every export, even after the weights have been removed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import axes
from compact_response import encoder, fit, readout, subset
from deformation_native import codec
from field_response.common import digest, require, save
from permanent_export import coordinates, render, tables, topology

FORMAT = "compact-physical-131"


def supported(top):
    require(
        not top.enabled
        and all(rule[0] != axes.THREE for t in top.templates.values() for rule in t.recipe),
        "No NH2 or THREE axis extensions in this profile",
    )


def validate(top, book):
    supported(top)
    meta = book["meta"]
    mode = meta["motion"]
    use = mode != subset.OFF
    require(
        book["format"] == FORMAT
        and book["context"] == top.record()
        and book["production"] is False
        and book["network_calls_per_step"] == 0
        and book["graphs"] == len(top.templates)
        and set(book["permanent"]) == set(top.templates)
        and book["units"] == dict(permanent=topology.UNITS, response=codec.UNITS if use else {})
        and meta["schema"] == subset.SCHEMA
        and meta["rank"] == top.rank
        and meta["prior"] == encoder.ARCHIVE
        and meta["variant"] in encoder.VARIANTS
        and meta["fit"] == (readout.FITTED if use else None)
        and mode in (*fit.ARMS, subset.OFF)
        and set(top.elements) <= set(meta["elements"])
        and bool(book["response"]) == use
        and (not use or (top.rank and set(book["response"]) == set(top.templates))),
        "Incompatible compact parameter table",
    )
    corrections = {}
    for k, t in top.templates.items():
        g = t.graph
        row = book["permanent"][k]
        z = g["z"].tolist()
        n = len(z)
        names = {"z", "q", "bonds"}
        if top.rank:
            names |= {"recipe", "coeff"}
        require(
            set(row) == names
            and row["z"] == z
            and row["bonds"] == g["pairs"].tolist()
            and row.get("recipe", []) == t.recipe,
            "Graph or permanent rank mismatch",
        )
        q = tables.numbers(row["q"], (n,))
        require(abs(q.sum()) < 1.0e-10, "Expected neutral molecule")
        arrays = [q[:, None]]
        if top.rank:
            arrays.append(tables.numbers(row["coeff"], (n, encoder.RANK[top.rank])))
        if use:
            corrections[k] = codec.parse(row, book["response"][k], mode)
            arrays.append(corrections[k].sites)
        values = np.column_stack(arrays)
        ids = g["equivalent"].numpy()
        require(
            all(np.ptp(values[ids == i], axis=0).max() < 1.0e-9 for i in np.unique(ids)),
            "Inconsistent equivalent sites",
        )
    return corrections


@torch.inference_mode()
def generate(top, model, w, meta):
    supported(top)
    require(
        model.rank == top.rank
        and set(top.elements) <= set(model.elements)
        and meta["budget"] == subset.state_count(model, w),
        "Incompatible network",
    )
    graphs = [t.graph for t in top.templates.values()]
    values = encoder.predict(model, graphs)
    mode = meta["motion"]
    output = {}
    extra = {}
    for (k, t), v in zip(top.templates.items(), values, strict=True):
        g = t.graph
        row = dict(q=v[:, 0].tolist(), z=g["z"].tolist(), bonds=g["pairs"].tolist())
        if top.rank:
            row.update(recipe=t.recipe, coeff=v[:, 1 : 1 + encoder.RANK[top.rank]].tolist())
        output[k] = row
        if model.motion:
            extra[k] = codec.serialize(readout.table(g, v, top.rank, w, mode))
    book = dict(
        format=FORMAT,
        context=top.record(),
        permanent=output,
        response=extra,
        graphs=len(graphs),
        network_calls_per_step=0,
        production=False,
        units=dict(permanent=topology.UNITS, response=codec.UNITS if model.motion else {}),
        meta=meta,
    )
    validate(top, book)
    return book


def write(dest, book):
    dest.mkdir(parents=True)
    token = save(dest / "parameters.json", book)
    (dest / "parameters.sha256").write_text(token + "  parameters.json\n")
    return token


def read(folder):
    path = folder / "parameters.json"
    token = digest(path)
    require(
        (folder / "parameters.sha256").read_text() == token + "  parameters.json\n",
        "Corrupt parameter table",
    )
    book = topology.load(path)
    context = book["context"]
    spec = {k: context["templates"][h] for k, h in context["references"].items()}
    top = topology.decode(dict(context["flags"], templates=spec))
    return top, book, validate(top, book)


def inputs(folder, request, *, on):
    top, book, extra = read(folder)
    require(type(on) is bool and (not on or bool(extra)), "Switch has no matching coefficients")
    ids, xyz = coordinates.bind(top, request)
    rows = [book["permanent"][v["graph"]] for v in ids]
    updates = [extra[v["graph"]] if on else None for v in ids]
    files = render.native(top, rows, xyz, "graph")
    if on:
        files = codec.inject(files, rows, updates)
    return rows, updates, xyz, files


def output(folder, request, dest, *, on):
    _, _, _, files = inputs(folder, request, on=on)
    dest.mkdir(parents=True)
    for name, text in files.items():
        (dest / name).write_text(text)
    return {name: digest(dest / name) for name in files}


def run(a):
    if a.action == "render":
        files = output(a.folder, topology.load(a.request), a.dest, on=a.response)
        print(save(a.dest / "files.json", files))
        return
    top = topology.decode(topology.load(a.topology))
    supported(top)
    if a.action == "slice":
        m, w = subset.select(a.student, a.study, top.elements, top.rank, a.variant, a.mode)
        print(subset.write(a.dest, m, w, a.mode))
        return
    m, w, meta = subset.load(a.archive, a.sha256)
    print(write(a.dest, generate(top, m, w, meta)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, args in (
        ("slice", ("topology", "student", "study", "dest")),
        ("generate", ("topology", "archive", "dest")),
        ("render", ("folder", "request", "dest")),
    ):
        s = sub.add_parser(action)
        for k in args:
            s.add_argument(k, type=Path)
        if action == "slice":
            s.add_argument("--variant", choices=encoder.VARIANTS, required=True)
            s.add_argument("--mode", choices=(*fit.ARMS, subset.OFF), required=True)
        if action == "generate":
            s.add_argument("--sha256", required=True)
        if action == "render":
            s.add_argument("--response", action="store_true")
    run(p.parse_args())
