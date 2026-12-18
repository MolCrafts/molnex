"""Pack independent CPU graphs for one-time table generation without geometry labels."""

from __future__ import annotations

import torch

from packed import packed_graph

ATOM_LIMIT = 512


def blocks(graphs, limit):
    if type(limit) is not int or limit < 1:
        raise ValueError("Invalid CPU atom limit")
    batch = []
    count = 0
    for g in graphs:
        n = len(g["z"])
        if n < 1:
            raise ValueError("Empty graph")
        if batch and count + n > limit:
            yield batch
            batch = []
            count = 0
        batch.append(g)
        count += n
    if batch:
        yield batch


def pack(graphs):
    if not graphs:
        raise ValueError("No graphs to pack")
    counts = []
    pairs = []
    equiv = []
    offset = 0
    for g in graphs:
        n = len(g["z"])
        if (
            n < 1
            or "owner" in g
            or len(g["node"]) != n
            or len(g["equivalent"]) != n
            or len(g["formal"]) != n
            or g["z"].device.type != "cpu"
            or g["node"].dtype != torch.float64
            or g["pairs"].shape != (len(g["edge"]), 2)
            or (g["pairs"] < 0).any()
            or (g["pairs"] >= n).any()
            or (g["equivalent"] < 0).any()
            or (g["equivalent"] >= n).any()
        ):
            raise ValueError("Invalid local molecule indices, size or precision")
        pairs.append(g["pairs"] + offset)
        equiv.append(g["equivalent"] + offset)
        counts.append(n)
        offset += n

    def cat(k):
        return torch.cat([g[k] for g in graphs])

    out = packed_graph(cat("node"), cat("edge"), torch.cat(pairs), cat("formal"), torch.cat(equiv))
    sizes = torch.tensor(counts, dtype=torch.long)
    out.update(
        z=cat("z"),
        n=sizes,
        owner=torch.arange(len(sizes)).repeat_interleave(sizes),
        mask=torch.ones(offset, dtype=torch.bool),
    )
    return out


def split_value(value, offset, end):
    if isinstance(value, dict):
        return {k: split_value(v, offset, end) for k, v in value.items()}
    return value[offset:end]


@torch.inference_mode()
def forward_batch(model, graphs):
    output = model(pack(graphs), reference=True)
    tables = []
    start = 0
    for g in graphs:
        end = start + len(g["z"])
        tables.append(split_value(output, start, end))
        start = end
    return tables


def infer(model, graphs, limit=ATOM_LIMIT):
    for batch in blocks(graphs, limit):
        yield batch, forward_batch(model, batch)
