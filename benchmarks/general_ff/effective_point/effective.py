"""Freeze the context-corrected point-charge path as a standalone subnetwork.

The effective graph charge approximates a complete electrostatic potential. It
cannot be used as the monopole of a permanent-multipole parameterization.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from torch import nn

from compact_delivery import parts
from compact_prior import archive, model
from compact_response import encoder, export, subset
from field_response.common import digest, require
from permanent_export import coordinates, render, tables, topology
from reference import ELEMENTS

KEY = "effective"
SCHEMA = "general-ff.effective.137.1"
FORMAT = "compact-effective-137"
CONTEXT = "context.npz"


class Point(nn.Module):
    """Shared local encoder followed by bounded antisymmetric bond transfers."""

    def __init__(self, physical, layers):
        super().__init__()
        require(physical.rank == 0 and not physical.motion, "Point encoder only")
        self.columns = physical.columns
        self.elements = physical.elements
        self.core = physical.core
        self.layers = layers
        self.eval().requires_grad_(False)

    def forward(self, g):
        require(set(g["z"].tolist()) <= set(self.elements), "Outside loaded elements")
        h = self.core.encoder(dict(g, node=g["node"][:, self.columns]))
        b = encoder.message(self.layers, g, h)
        _, updated = model.terms(self.core, g, h, b)
        return model.transfer(g, updated)[:, None]


def budget(elements):
    # 256 per element input column, 12 common descriptor columns, B7 context weights.
    total = 936704 - 256 * (len(ELEMENTS) - len(elements)) + 197888
    return dict(neural=total, buffers=0, constants=0, combined=total)


def metadata(elements):
    require(
        isinstance(elements, (list, tuple))
        and elements
        and all(type(z) is int and z in ELEMENTS for z in elements)
        and list(elements) == sorted(set(elements)),
        "Unknown or duplicate elements",
    )
    return dict(
        schema=SCHEMA,
        variant=KEY,
        prior=encoder.ARCHIVE,
        elements=list(elements),
        rank=0,
        motion="off",
        fit=None,
        budget=budget(elements),
    )


def point_only(rank, motion):
    require(
        type(rank) is int and rank == 0 and motion == "off",
        "Effective charges require permanent_rank=0 and motion=off",
    )


def plan(path, stamp, elements, rank=0, motion="off"):
    point_only(rank, motion)
    result = parts.plan(path, stamp, elements, 0, "physical", "off")
    meta = metadata(result["elements"])
    desc = json.loads((path / "index.json").read_bytes())["shards"][CONTEXT]
    result["files"][CONTEXT] = desc
    result["combined"] += desc["slots"]
    result["variant"] = KEY
    require(
        result["buffers"] == 0 and result["combined"] == meta["budget"]["combined"],
        "Wrong effective weight count",
    )
    return result


def load(path, stamp, elements, rank=0, motion="off"):
    choice = plan(path, stamp, elements, rank, motion)
    core, _ = parts.load(path, stamp, choice["elements"], 0, "physical", "off")
    layers = archive.skeleton("prior").layers
    file = path / CONTEXT
    require(digest(file) == choice["files"][CONTEXT]["hash"], "Altered effective context")
    with np.load(file, allow_pickle=False) as data:
        schema = layers.state_dict()
        require(set(data) == {"layers." + k for k in schema}, "Unexpected context layers")
        state = {k: torch.from_numpy(data["layers." + k]) for k in schema}
    restore(layers, state)
    net = Point(core, layers)
    require(subset.state_count(net, {}) == budget(net.elements), "Unexpected capacity")
    return net


def restore(net, state):
    expected = net.state_dict()
    require(
        set(state) == set(expected)
        and all(
            t.dtype == expected[k].dtype
            and t.shape == expected[k].shape
            and torch.isfinite(t).all()
            for k, t in state.items()
        ),
        "Unexpected effective tensors",
    )
    net.load_state_dict(state, strict=True, assign=True)
    net.eval().requires_grad_(False)


def write(dest, net):
    meta = metadata(net.elements)
    require(
        not dest.exists() and subset.state_count(net, {}) == meta["budget"],
        "Invalid archive destination or count",
    )
    state = {
        k: t.detach().clone(memory_format=torch.contiguous_format)
        for k, t in net.state_dict().items()
    }
    torch.save({"meta": meta, "weights": state}, dest)
    return digest(dest)


def restore_archive(payload):
    require(set(payload) == {"meta", "weights"}, "Unexpected effective data")
    meta = payload["meta"]
    require(meta == metadata(meta["elements"]), "Wrong effective schema")
    shell = archive.skeleton("prior")
    core = encoder.Physical(shell, "physical", meta["elements"], 0, motion=False)
    net = Point(core, shell.layers)
    restore(net, payload["weights"])
    require(subset.state_count(net, {}) == meta["budget"], "Unexpected effective capacity")
    return net


def header(top, elements):
    export.supported(top)
    point_only(top.rank, "off")
    require(set(top.elements) <= set(elements), "Missing elements")
    return dict(
        format=FORMAT,
        meta=metadata(elements),
        context=top.record(),
        production=False,
        graphs=len(top.templates),
        network_calls_per_step=0,
        units={"permanent": {"charge": "e"}, "response": {}},
        response={},
    )


def validate(top, book):
    base = header(top, book["meta"]["elements"])
    rows = book["permanent"]
    require(
        set(book) == set(base) | {"permanent"}
        and all(book[k] == v for k, v in base.items())
        and set(rows) == set(top.templates),
        "Incompatible effective point table",
    )
    for h, t in top.templates.items():
        g, row = t.graph, rows[h]
        require(
            set(row) == {"z", "bonds", "q"}
            and row["z"] == g["z"].tolist()
            and row["bonds"] == g["pairs"].tolist(),
            "Wrong effective graph",
        )
        q = tables.numbers(row["q"], (len(g["z"]),))
        ids = g["equivalent"].numpy()
        require(
            abs(q.sum()) < 1e-10 and all(np.ptp(q[ids == i]) < 1e-9 for i in np.unique(ids)),
            "Effective charges violate neutrality or equivalence",
        )


@torch.inference_mode()
def generate(top, net):
    book = header(top, net.elements)
    require(
        isinstance(net, Point) and subset.state_count(net, {}) == book["meta"]["budget"],
        "Not the effective network",
    )
    graphs = [t.graph for t in top.templates.values()]
    values = encoder.predict(net, graphs)
    book["permanent"] = {
        key: dict(q=y[:, 0].tolist(), z=g["z"].tolist(), bonds=g["pairs"].tolist())
        for key, g, y in zip(top.templates, graphs, values, strict=True)
    }
    validate(top, book)
    return book


def inputs(folder, request, *, on):
    require(on is False, "Cannot add motion to effective charges")
    path = folder / "parameters.json"
    require(
        (folder / "parameters.sha256").read_text() == digest(path) + "  parameters.json\n",
        "Corrupt effective point table",
    )
    book = topology.load(path)
    ctx = book["context"]
    templates = {k: ctx["templates"][h] for k, h in ctx["references"].items()}
    top = topology.decode(dict(ctx["flags"], templates=templates))
    validate(top, book)
    ids, xyz = coordinates.bind(top, request)
    rows = [book["permanent"][v["graph"]] for v in ids]
    return rows, xyz, render.native(top, rows, xyz, "graph")


def output(folder, request, dest, *, on):
    _, _, files = inputs(folder, request, on=on)
    dest.mkdir(parents=True)
    for k, text in files.items():
        (dest / k).write_text(text)
    return {k: digest(dest / k) for k in files}
