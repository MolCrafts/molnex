"""A molecular graph encoder with physically separable outputs for offline use.

The frozen covalent features are shared by the physical and effective branches.
Training uses fixed-size element tiles. The unpadded CPU reference groups atoms
by element with separate linear transforms. All coordinates remain in the loss.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.functional import silu

from network import group_mean
from permanent import PreNormEncoder
from reference import ELEMENTS
from routed.message import DEPTH as BASE_DEPTH
from routed.message import LIMIT, Message, context, element_set

WIDTH = 512
DEPTH = 8
RANK = 256
GLOBAL = 64
TILE = 512
PROFILES = ("joint", "effective", "physical", "cloud")


class Tiles(NamedTuple):
    gather: torch.Tensor
    scatter: torch.Tensor
    types: torch.Tensor


def tile_plan(labels, count, tile):
    """Route each atom once, padding every occupied group to a whole tile.

    The number of tiles is a static upper bound. Unused slots gather a legal
    row but have no consumer and contribute exactly zero to the backward pass.
    """
    n = len(labels)
    total = (n + tile - 1) // tile + count - 1
    size = labels.new_zeros(count).scatter_add_(0, labels, torch.ones_like(labels))
    end = size.cumsum(0)
    span = (size + tile - 1) // tile
    stop = span.cumsum(0)
    ids = torch.argsort(labels, stable=True)
    types = torch.searchsorted(
        stop, torch.arange(total, device=labels.device), right=True
    ).clamp_max(count - 1)
    gap = (stop - span) * tile - (end - size)
    atom = torch.arange(total * tile, device=labels.device)
    take = (atom - gap.index_select(0, types).repeat_interleave(tile)).clamp(0, n - 1)
    source = ids.index_select(0, take)
    destination = torch.arange(n, device=labels.device) + gap.index_select(
        0, labels.index_select(0, ids)
    )
    reverse = torch.empty_like(ids).scatter_(0, ids, destination)
    return Tiles(source, reverse, types)


def average(g, signals):
    """Broadcast one mean per input molecule, masking all padded atoms."""
    if "owner" not in g:
        return signals.mean(0, keepdim=True).expand_as(signals)
    idx = g["owner"]
    buf = signals.new_zeros((len(g["n"]), signals.shape[1]))
    buf.index_add_(0, idx, signals * g["mask"][:, None])
    return (buf / g["n"].clamp_min(1)[:, None]).index_select(0, idx)


class ElementUpdate(nn.Module):
    def __init__(self, count, width, rank):
        super().__init__()
        self.count = count
        self.up = nn.Parameter(torch.empty((count, width, rank)))
        self.down = nn.Parameter(torch.empty((count, rank, width)))
        nn.init.uniform_(self.up, -1 / math.sqrt(width), 1 / math.sqrt(width))
        nn.init.uniform_(self.down, -1 / math.sqrt(rank), 1 / math.sqrt(rank))

    def forward(self, x, plan):
        if isinstance(plan, Tiles):
            group = x.index_select(0, plan.gather).view(len(plan.types), -1, x.size(1))
            h = torch.bmm(group, self.up.index_select(0, plan.types))
            y = torch.bmm(silu(h), self.down.index_select(0, plan.types))
            return y.flatten(0, 1).index_select(0, plan.scatter)
        # Independent CPU implementation. No large padded matrices at export.
        y = torch.zeros_like(x)
        for k, idx in plan:
            h = x.index_select(0, idx) @ self.up[k]
            y.index_copy_(0, idx, silu(h) @ self.down[k])
        return y


class ContextLayer(nn.Module):
    def __init__(self, count, width, rank):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.message = nn.Linear(width, width)
        self.gates = nn.Linear(6, width // 2)
        self.mixing = nn.Sequential(
            nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
        )
        self.element = ElementUpdate(count, width, rank)

    def forward(self, x, g, plan):
        y = self.norm(x)
        node = self.message(y)
        left, summary, right = node.split((x.size(1) // 2 - GLOBAL, GLOBAL, x.size(1) // 2), dim=1)
        i, j = g["pairs"].unbind(1)
        gate = 1 + 0.5 * torch.tanh(self.gates(g["edge"]))
        neigh = torch.zeros_like(right)
        neigh.index_add_(0, i, gate * right.index_select(0, j))
        neigh.index_add_(0, j, gate * right.index_select(0, i))
        mixed = torch.cat((left, average(g, summary), neigh / g["degree"][:, None]), 1)
        return x + 0.25 * (self.mixing(mixed) + self.element(y, plan))


class Backbone(nn.Module):
    def __init__(self, count, width, depth, rank):
        super().__init__()
        self.start = nn.Linear(256 + 4, width)
        self.layers = nn.ModuleList(ContextLayer(count, width, rank) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden, cues, g, plan):
        x = self.start(torch.cat((hidden, cues), dim=1))
        for layer in self.layers:
            x = layer(x, g, plan)
        return self.norm(x)


class Redistribution(nn.Module):
    """Bounded bond transfer plus a molecule-centred long-range correction."""

    def __init__(self, width):
        super().__init__()
        self.atom = nn.Linear(width, 1, bias=False)
        self.bond = nn.Sequential(
            nn.Linear(2 * width + 6, 256), nn.SiLU(), nn.Linear(256, 1, bias=False)
        )
        nn.init.normal_(self.bond[-1].weight, std=0.0005)
        nn.init.normal_(self.atom.weight, std=0.0005)

    def forward(self, x, g, base):
        i, j = g["pairs"].unbind(1)
        xi, xj = x.index_select(0, i), x.index_select(0, j)
        f = self.bond(torch.cat((xi, xj, g["edge"]), 1))
        r = self.bond(torch.cat((xj, xi, g["edge"]), 1))
        transfer = base + 0.125 * torch.tanh((f - r).flatten())
        local = g["formal"].index_add(0, j, transfer).index_add(0, i, -transfer)
        shift = 0.015 * torch.tanh(self.atom(x))
        raw = local + (shift - average(g, shift)).flatten()
        return group_mean(raw, g["equivalent"], g["count"])


class Core(nn.Module):
    """A single copy of the B5-all features and antisymmetric bond readout."""

    def __init__(self, columns):
        super().__init__()
        self.encoder = PreNormEncoder(4, 256)
        if columns != 24:
            self.encoder.node = nn.Linear(columns, 256)
        self.flow = nn.Sequential(nn.Linear(518, 256), nn.SiLU(), nn.Linear(256, 1, bias=False))
        self.requires_grad_(False)

    def transfer(self, g, h):
        i, j = g["pairs"].unbind(1)
        xi, xj = h.index_select(0, i), h.index_select(0, j)
        f = self.flow(torch.cat((xi, xj, g["edge"]), 1))
        r = self.flow(torch.cat((xj, xi, g["edge"]), 1))
        return (f - r).flatten() * 0.25


class EffectiveReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(Message(1) for _ in range(BASE_DEPTH)).requires_grad_(False)
        self.delta = Redistribution(width)

    def forward(self, x, g, h, base, cues, core):
        i, j = g["pairs"].unbind(1)
        endpoints = torch.cat((i, j)), torch.cat((j, i))
        for layer in self.layers:
            h = layer(h, cues, endpoints, g["degree"], None)
        updated = base + LIMIT * torch.tanh((core.transfer(g, h) - base) / LIMIT)
        return self.delta(x, g, updated)


class DensityReadout(nn.Module):
    """Only the outer-shell width is needed when the permanent rank is zero."""

    def __init__(self, width, cloud_only):
        super().__init__()
        channels = 1 if cloud_only else 6
        self.sites = nn.Sequential(
            nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, channels)
        ).requires_grad_(False)
        self.register_buffer("prior", torch.zeros(54, 5, 2, dtype=torch.double))
        self.register_buffer("slots", torch.ones(54, dtype=torch.long))
        self.register_buffer("order", torch.arange(5))
        self.register_buffer("scales", torch.ones(channels, dtype=torch.double))
        self.register_buffer("core_adjust", torch.zeros_like(self.prior))
        self.delta = Redistribution(width)
        self.residual = nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, channels))
        nn.init.normal_(self.residual[-1].weight, std=0.0005)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x, g, h, base):
        q = self.delta(x, g, base)
        values = self.sites(h) + 0.25 * torch.tanh(self.residual(x))
        raw = group_mean(values, g["equivalent"], g["count"]) * self.scales
        z = g["z"]
        last = self.slots.index_select(0, z)[:, None] - 1
        inner = self.order[None] < last
        outer = self.order[None] == last
        source = self.prior.index_select(0, z)
        adj = 0.05 * torch.tanh(self.core_adjust).index_select(0, z) * inner[:, :, None]
        core_pop = source[:, :, 0] * torch.exp(adj[:, :, 0]) * inner
        valence = z - q - core_pop.sum(1)
        pop = core_pop + outer * valence[:, None]
        width = source[:, :, 1] * torch.exp(adj[:, :, 1] + outer * raw[:, :1].clamp(-1.5, 1.5))
        return dict(
            charge=q,
            coefficients=raw[:, 1:],
            shell_population=pop,
            shell_inverse_width=width,
            valence=valence,
        )


class Medium(nn.Module):
    """One frozen input encoder and trainable context for both static tables."""

    def __init__(
        self, elements=ELEMENTS, profile="joint", *, width=WIDTH, depth=DEPTH, rank=RANK, tile=TILE
    ):
        super().__init__()
        if profile not in PROFILES or width <= 2 * GLOBAL or min(depth, rank, tile) < 1:
            raise ValueError("Unsupported Medium configuration")
        self.profile = profile
        self.elements = element_set(elements)
        self.tile = tile
        cols = [ELEMENTS.index(z) for z in self.elements] + list(range(len(ELEMENTS), 24))
        self.register_buffer("columns", torch.tensor(cols), persistent=False)
        self.core = Core(len(cols))
        self.backbone = Backbone(len(self.elements), width, depth, rank)
        self.effective = EffectiveReadout(width) if profile in ("joint", "effective") else None
        self.physical = (
            DensityReadout(width, profile == "cloud") if profile != "effective" else None
        )

    @torch.no_grad()
    def restore_parents(self, b5, b7):
        if self.profile != "joint" or self.elements != ELEMENTS:
            raise ValueError("The initial checkpoint must have every branch and element")
        base = {k: v for k, v in b5.items() if k.startswith(("encoder.", "flow."))}
        if not all(torch.equal(t, b7[k]) for k, t in base.items()):
            raise ValueError("B7-S does not share the B5-all core")
        self.core.load_state_dict(base)
        self.effective.layers.load_state_dict(
            {k.removeprefix("layers."): v for k, v in b7.items() if k.startswith("layers.")}
        )
        sites = {k: v for k, v in b5.items() if k not in base}
        data = self.physical.state_dict()
        if sites.keys() != {k for k in data if not k.startswith(("residual.", "delta."))}:
            raise ValueError("Physical parameter keys changed")
        self.physical.load_state_dict({**data, **sites})

    def trainable(self):
        return [v for v in self.parameters() if v.requires_grad]

    def forward(self, g, *, reference=False):
        if self.elements != ELEMENTS:
            if not set(g["z"].tolist()) <= set(self.elements):
                raise ValueError("A requested element file was not loaded")
            g = dict(g, node=g["node"].index_select(1, self.columns))
        if reference:
            plan = []
            for i, z in enumerate(self.elements):
                where = torch.where(g["z"] == z)[0]
                if where.numel():
                    plan.append((i, where))
        else:
            labels = g["node"][:, : len(self.elements)].argmax(1)
            plan = tile_plan(labels, len(self.elements), self.tile)
        h = self.core.encoder(g)
        base = self.core.transfer(g, h)
        cues = context(g)
        x = self.backbone(h, cues, g, plan)
        out = {}
        if self.effective is not None:
            out["effective"] = self.effective(x, g, h, base, cues, self.core)
        if self.physical is not None:
            out["physical"] = self.physical(x, g, h, base)
        return out
