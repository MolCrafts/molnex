"""Generate static graph tables, or render them without loading any network."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from deformation import basis, records, response
from deformation_native import codec
from field_response.common import digest, require, save
from medium import shards
from network import group_mean
from permanent_export import infer, topology


def graph(template, row, h):
    g = template.graph
    n = len(row["z"])
    q = np.asarray(row["q"])
    coeff = np.zeros((n, 5))
    coeff[:, : len(row["coeff"][0])] = np.asarray(row["coeff"])
    x = group_mean(h, g["equivalent"], g["count"]).numpy()
    state = np.column_stack((q, coeff, x))
    return records.Graph(
        np.array(row["z"]),
        g["edge"].numpy(),
        np.array(row["bonds"]),
        g["node"].numpy(),
        g["equivalent"].numpy(),
        np.asarray(template.recipe),
        state,
    )


@torch.inference_mode()
def infer_once(top, model):
    codec.compatible(top)
    hidden = []
    hook = model.backbone.register_forward_hook(lambda mod, args, y: hidden.append(y))
    try:
        data = infer.predict(top, model, None)
    finally:
        hook.remove()
    sizes = [len(t.graph["z"]) for t in top.templates.values()]
    require(
        len(hidden) == data["batches"] and sum(len(t) for t in hidden) == sum(sizes),
        "Graph pass count",
    )
    states = torch.cat(hidden).split(sizes)
    return data, {
        k: graph(t, data["tables"][k], h)
        for (k, t), h in zip(top.templates.items(), states, strict=True)
    }


def generate(top, source, development, arms, dest):
    codec.compatible(top)
    require(
        arms and set(arms) <= set(codec.ARMS) and len(arms) == len(set(arms)),
        "Unexpected response variant",
    )
    model, info = shards.load(source / "b8m", top.elements, top.profile, expected_hash=topology.R1)
    data, graphs = infer_once(top, model)
    w = basis.geometry(development)
    weights = response.chosen(development)
    files = {}
    for arm in arms:
        updates = {k: response.export(g, w, weights[arm]) for k, g in graphs.items()}
        folder = dest / arm
        folder.mkdir(parents=True)
        files[arm] = codec.write(folder, top, data, arm, updates)
        t, d, check, token = codec.read(folder)
        require(
            t.record() == top.record()
            and d == data
            and files[arm] == token
            and set(check) == set(graphs),
            "Failed round trip",
        )
    return dict(
        program=digest(__file__),
        codec=digest(codec.__file__),
        r1=topology.R1,
        elements=top.elements,
        profile=top.profile,
        parameters=info["retained"],
        shape_numbers=sum(v.size for k, v in w.items() if k != "coverage"),
        response_numbers={k: weights[k].size for k in arms},
        unique=data["graph_evaluations"],
        batches=data["batches"],
        files=files,
    )


def render(folder, request, dest, on):
    files = codec.render(folder, request, on=on)
    dest.mkdir(parents=True)
    for name, value in files.items():
        (dest / name).write_text(value)
    return dict(
        files={name: digest(dest / name) for name in files},
        response=on,
        network_calls=0,
        units="real",
        production=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    g = sub.add_parser("generate")
    for k in ("topology", "source", "development", "dest"):
        g.add_argument(k, type=Path)
    g.add_argument("--arm", choices=codec.ARMS, required=True)
    r = sub.add_parser("render")
    for k in ("folder", "request", "dest"):
        r.add_argument(k, type=Path)
    r.add_argument("--response", action="store_true")
    a = p.parse_args()
    if a.action == "generate":
        result = generate(
            topology.decode(topology.load(a.topology)), a.source, a.development, [a.arm], a.dest
        )
    else:
        result = render(a.folder, topology.load(a.request), a.dest, a.response)
    print(save(a.dest / "metadata.json", result))
