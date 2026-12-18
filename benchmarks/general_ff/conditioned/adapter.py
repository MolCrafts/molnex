"""Optional one-shot effective charges from one unwrapped reference conformer.

No trajectory state is consumed. Pair environments are entirely intramolecular.
The CPU path sums the full molecular pair matrix. Training uses a packed atom
budget and a fixed-width list bounded by the largest molecule in the corpus.
"""

from __future__ import annotations

import torch
from torch import nn

from medium.model import WIDTH as BASE
from medium.model import Medium, average, tile_plan
from network import group_mean
from reference import ELEMENTS
from routed.message import context

LIMIT = 70
WIDTH = 128
CHANNELS = 16
RADIAL = 8
FLOW = 0.1
SHIFT = 0.01


def neighbourhood(g):
    x = g["x"]
    if "owner" not in g:
        idx = torch.arange(len(x), device=x.device)
        return idx.expand(len(x), -1), idx[:, None] != idx[None, :]
    owner = g["owner"]
    size = g["n"]
    origin = (torch.cumsum(size, 0) - size).index_select(0, owner)
    col = torch.arange(LIMIT, device=x.device)
    idx = origin[:, None] + col[None, :]
    keep = (col[None, :] < size.index_select(0, owner)[:, None]) & g["mask"][:, None]
    live = keep & (idx != torch.arange(len(x), device=x.device)[:, None])
    return torch.where(live, idx, torch.arange(len(x), device=x.device)[:, None]), live


def geometry(g, source, centres, scales):
    idx, live = neighbourhood(g)
    x = g["x"]
    delta = x.index_select(0, idx.flatten()).reshape(*idx.shape, 3) - x[:, None, :]
    s = (delta * delta).sum(-1)
    radius = s.clamp_min(1e-12).sqrt()
    soft = (s + 1).rsqrt()
    shell = torch.exp(-((radius[..., None] - centres) * scales).square())
    scalar = torch.cat((soft[..., None], soft.square()[..., None], shell), -1)
    near = delta * soft.pow(3)[..., None]
    far = near * (1 - torch.exp(-s.square() / 64))[..., None]
    kernel = torch.cat((scalar, near, far), -1) * live[..., None]
    if "owner" not in g:
        # No gather table or padded slots in the explicit CPU reference.
        result = torch.einsum("ijk,jd->ikd", kernel, source)
    else:
        neighbours = source.index_select(0, idx.flatten()).reshape(*idx.shape, source.size(1))
        result = torch.bmm(kernel.transpose(1, 2), neighbours)
    scalar, near, far = result.split((RADIAL, 3, 3), 1)
    vector = torch.cat((near, far), -1)
    invariants = torch.cat((scalar.flatten(1), vector.square().sum(1)), 1)
    return invariants, vector


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "centres", torch.tensor([1.1, 1.5, 2.3, 3.0, 4.0, 5.5], dtype=torch.double)
        )
        self.register_buffer(
            "scales", torch.tensor([5.0, 4.0, 2.0, 1.7, 1.2, 0.7], dtype=torch.double)
        )
        self.node = nn.Sequential(nn.Linear(BASE + 1, WIDTH), nn.SiLU(), nn.LayerNorm(WIDTH))
        self.source = nn.Linear(WIDTH, CHANNELS - 1)
        self.mix = nn.Sequential(
            nn.Linear(WIDTH + (RADIAL + 2) * CHANNELS, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.LayerNorm(WIDTH),
        )
        self.bond = nn.Sequential(
            nn.Linear(2 * WIDTH + 4 * CHANNELS + 6 + 1, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 1, bias=False),
        )
        self.atom = nn.Linear(WIDTH, 1, bias=False)
        nn.init.normal_(self.atom.weight, std=0.0005)
        nn.init.normal_(self.bond[-1].weight, std=0.0005)

    def forward(self, g, h, q0):
        nodes = self.node(torch.cat((h, q0[:, None]), 1))
        feature = torch.cat((q0[:, None], 0.125 * torch.tanh(self.source(nodes))), 1)
        scalar, vector = geometry(g, feature, self.centres, self.scales)
        y = nodes + self.mix(torch.cat((nodes, scalar), 1))
        i, j = g["pairs"].unbind(1)
        x = g["x"]
        ray = x.index_select(0, j) - x.index_select(0, i)
        distance = ray.norm(dim=1, keepdim=True).clamp_min(1e-8)
        unit = ray / distance
        p = (vector.index_select(0, i) * unit[:, :, None]).sum(1)
        r = -(vector.index_select(0, j) * unit[:, :, None]).sum(1)
        a, b = y.index_select(0, i), y.index_select(0, j)
        edge = torch.cat((g["edge"], distance - 1.3), 1)
        f = self.bond(torch.cat((a, b, p, r, edge), 1))
        rev = self.bond(torch.cat((b, a, r, p, edge), 1))
        transfer = FLOW * torch.tanh(f - rev).flatten()
        shift = SHIFT * torch.tanh(self.atom(y))
        raw = q0 + (shift - average(g, shift)).flatten()
        raw = raw.index_add(0, j, transfer).index_add(0, i, -transfer)
        return group_mean(raw, g["equivalent"], g["count"])


class Conditioned(nn.Module):
    """Only the effective charge branch of a pinned Medium parent can be used."""

    def __init__(self, parent):
        super().__init__()
        if not isinstance(parent, Medium) or parent.profile != "effective":
            raise ValueError("Expected the Medium effective charge path")
        self.parent = parent.requires_grad_(False)
        self.adapter = Adapter()

    def trainable(self):
        return list(self.adapter.parameters())

    def features(self, g, reference):
        parent = self.parent
        if parent.elements != ELEMENTS:
            if not set(g["z"].tolist()) <= set(parent.elements):
                raise ValueError("Unloaded element")
            g = dict(g, node=g["node"].index_select(1, parent.columns))
        if reference:
            schedule = []
            for i, z in enumerate(parent.elements):
                ids = torch.where(g["z"] == z)[0]
                if ids.numel():
                    schedule.append((i, ids))
        else:
            ids = g["node"][:, : len(parent.elements)].argmax(1)
            schedule = tile_plan(ids, len(parent.elements), parent.tile)
        h = parent.core.encoder(g)
        base = parent.core.transfer(g, h)
        cues = context(g)
        ctx = parent.backbone(h, cues, g, schedule)
        q = parent.effective(ctx, g, h, base, cues, parent.core)
        return ctx, q

    def forward(self, g, *, reference=False):
        h, q = self.features(g, reference)
        return self.adapter(g, h, q), q
