"""Frozen small-graph encoder. Load only the compact prior and independently slice atomic inputs."""

from __future__ import annotations

import torch
from torch import nn

from compact_prior import archive, model
from field_response.common import require
from medium import batch
from network import group_mean
from nonbonded.identity import digest, read
from reference import ELEMENTS
from routed.message import context

ARCHIVE = "92fa3a615fe1d732d70edb33a52f4245a0b9e93fa42acef9605180cbb891886d"
VARIANTS = ("shared", "physical")
RANK = (0, 2, 5)


def prior(root):
    proof = read(root / "records/latency.json", ARCHIVE)
    require(proof["loader"] == digest(archive.__file__), "Archive code changed")
    return archive.load(root / "archives/prior.pt", "prior", proof["models"]["prior"]["stamp"])


def message(layers, g, h):
    b = h
    cues = context(g)
    i, j = g["pairs"].unbind(1)
    ends = torch.cat((i, j)), torch.cat((j, i))
    for layer in layers:
        b = layer(b, cues, ends, g["degree"], None)
    return b


def states(g, h, b):
    y = h if b is None else torch.cat((h, b), dim=1)
    return group_mean(y, g["equivalent"], g["count"])


class Physical(nn.Module):
    """Bare q, local dipoles and quadrupoles. No shell, short-range or polarization head."""

    def __init__(self, small, variant, elements, rank, *, motion=True):
        super().__init__()
        require(
            variant in VARIANTS
            and type(rank) is int
            and rank in (0, 1, 2)
            and type(motion) is bool
            and (not motion or rank > 0),
            "Unsupported small profile",
        )
        selected = sorted(set(elements))
        require(selected and all(z in ELEMENTS for z in selected), "Unsupported element")
        self.variant = variant
        self.rank = rank
        self.motion = motion
        self.elements = tuple(selected)
        self.columns = [ELEMENTS.index(z) for z in selected] + list(range(len(ELEMENTS), 24))
        self.core = small.core
        node = self.core.encoder.node
        require(node.in_features == 24, "Apply one slice per reader")
        node.in_features = len(self.columns)
        node.weight = nn.Parameter(node.weight[:, self.columns].contiguous(), requires_grad=False)
        if motion and variant == "shared":
            self.layers = small.layers
        if rank:
            k = RANK[rank]
            self.sites = small.sites
            last = self.sites[-1]
            last.weight = nn.Parameter(last.weight[1 : k + 1].clone(), requires_grad=False)
            last.bias = nn.Parameter(last.bias[1 : k + 1].clone(), requires_grad=False)
            last.out_features = k
            self.register_buffer("scales", small.scales[1 : k + 1].clone())
        self.eval().requires_grad_(False)

    def forward(self, g):
        require(set(g["z"].tolist()) <= set(self.elements), "Outside loaded elements")
        h = self.core.encoder(dict(g, node=g["node"][:, self.columns]))
        q = model.transfer(g, self.core.transfer(g, h))
        coeff = (
            group_mean(self.sites(h), g["equivalent"], g["count"]) * self.scales
            if self.rank
            else h.new_empty((len(h), 0))
        )
        out = [q[:, None], coeff]
        if self.motion:
            b = message(self.layers, g, h) if self.variant == "shared" else None
            out.append(states(g, h, b))
        return torch.cat(out, dim=1)


def predict(net, graphs, cap=1024):
    for block in batch.blocks(graphs, cap):
        n = [len(g["z"]) for g in block]
        result = net(batch.pack(block))
        require(torch.isfinite(result).all(), "Unphysical table")
        for g, y in zip(block, result.split(n), strict=True):
            require(abs(y[:, 0].sum() - g["formal"].sum()) < 1.0e-10, "Net charge drift")
            yield y.numpy()


@torch.inference_mode()
def joint(net, graphs, cap=1024):
    # For ESP diagnostics only. The wider caller explicitly requests both branches.
    for block in batch.blocks(graphs, cap):
        g = batch.pack(block)
        captures = []
        hooks = [
            m.register_forward_hook(lambda mod, args, y: captures.append(y))
            for m in (net.core.encoder, net.layers[-1])
        ]
        try:
            y = net(g, reference=True)
        finally:
            for hook in hooks:
                hook.remove()
        h = states(g, *captures)
        p = y["physical"]
        table = torch.column_stack(
            (
                y["effective"],
                p["charge"],
                p["coefficients"],
                p["shell_population"],
                p["shell_inverse_width"],
            )
        )
        require((p["valence"] > 0).all() and torch.isfinite(table).all(), "Prior values")
        sizes = [len(r["z"]) for r in block]
        for v, u in zip(table.split(sizes), h.split(sizes), strict=True):
            yield v.numpy(), u.numpy()
