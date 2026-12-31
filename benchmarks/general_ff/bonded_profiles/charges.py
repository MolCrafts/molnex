"""Single pass through frozen #137. Coordinates and force labels are absent here."""

from __future__ import annotations

import torch

from chemistry import features, numbers
from compact_response import encoder
from effective_point import effective
from field_response.common import require
from medium import batch
from predict import graph
from reference import ELEMENTS

INDEX = "5b068d596778fdb1d4bb74cf24a6b8dfc30eeb42e03f42b25522bec020b75ab4"


def load(weights, elements=ELEMENTS):
    return effective.load(weights, INDEX, list(elements))


def topology(mol):
    return graph(numbers(mol), features(mol))


@torch.inference_mode()
def encode(net, graphs, capacity=1024, *, states=True):
    for block in batch.blocks(graphs, capacity):
        g = batch.pack(block)
        hs = []
        handles = (
            [
                module.register_forward_hook(lambda _m, _args, val: hs.append(val))
                for module in (net.core.encoder, net.layers[-1])
            ]
            if states
            else []
        )
        try:
            q = net(g)
        finally:
            for h in handles:
                h.remove()
        if states:
            y = torch.cat((q, encoder.states(g, *hs)), dim=1)
        else:
            y = q
        require(torch.isfinite(y).all(), "Nonfinite prior")
        for r, v in zip(block, y.split([len(b["z"]) for b in block]), strict=True):
            require(
                abs(v[:, 0].sum()) < 1e-10 and not torch.any(r["formal"]), "Expected neutral graph"
            )
            yield v.numpy().copy()
