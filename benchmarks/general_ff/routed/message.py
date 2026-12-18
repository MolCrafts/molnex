"""Effective charges with optional element-specific send and receive transforms.

Only the frozen covalent encoder, frozen bond flow and two message layers are
needed at export time. The target density and all coordinates stay outside
this module. Both ends of each covalent edge participate in the routing.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.functional import layer_norm, linear, silu

from network import group_mean
from permanent import PreNormEncoder
from reference import ELEMENTS

WIDTH = 256
LATENT = 128
CONTEXT = 4
DEPTH = 2
LIMIT = 0.25
SCALE = 0.25
CORE = 936704
PER_BLOCK = DEPTH * LATENT * (WIDTH + CONTEXT + 1 + 2 * WIDTH)
ARMS = ("b7s", "b7e")


def element_set(values):
    items = tuple(values)
    if (
        not items
        or any(type(z) is not int or z not in ELEMENTS for z in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError("Expected a nonempty set of distinct supported atomic numbers")
    return tuple(sorted(items))


def context(g):
    """Derive charges from input formal states even if labels exist in a training batch."""
    formal = g["formal"]
    if "owner" in g:
        owner = g["owner"]
        n = g["n"].to(formal.dtype).clamp_min(1)
        counts = n.index_select(0, owner)
        net = torch.zeros_like(n).index_add(0, owner, formal * g["mask"]).index_select(0, owner)
    else:
        counts = torch.full_like(formal, len(formal))
        net = formal.sum().expand_as(formal)
    return torch.stack((net, net.abs(), net / counts, counts / 32), dim=1)


class Message(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.count = count
        self.send = nn.Linear(WIDTH + CONTEXT, count * LATENT)
        self.receive = nn.Linear(count * 2 * LATENT, WIDTH, bias=False)

    @torch.no_grad()
    def reset_same(self, generator):
        """Match the initial active functions exactly between both controls."""
        bound = 1 / math.sqrt(WIDTH + CONTEXT)
        for param in (self.send.weight, self.send.bias):
            first = param[:LATENT].uniform_(-bound, bound, generator=generator)
            for row in param.split(LATENT)[1:]:
                row.copy_(first)
        self.receive.weight.zero_()

    def block(self, i):
        a = slice(i * LATENT, (i + 1) * LATENT)
        b = slice(i * 2 * LATENT, (i + 1) * 2 * LATENT)
        return self.send.weight[a], self.send.bias[a], self.receive.weight[:, b]

    def forward(self, h, global_features, edges, degree, mask, groups=None):
        x = torch.cat([layer_norm(h, (WIDTH,)), global_features], 1)
        if groups is None:
            u = self.send(x)
            if mask is not None:
                u = (u.view(-1, self.count, LATENT) * mask).sum(1)
        else:
            u = h.new_zeros((len(h), LATENT))
            for k, idx in groups:
                w, bias, _ = self.block(k)
                u.index_copy_(0, idx, linear(x.index_select(0, idx), w, bias))
        u = silu(u)
        src, dst = edges
        messages = torch.zeros_like(u).index_add(0, dst, u.index_select(0, src))
        joined = torch.cat((u, messages / degree[:, None]), 1)
        if groups is None:
            inp = joined if mask is None else (joined[:, None, :] * mask).flatten(1)
            update = self.receive(inp)
        else:
            update = torch.zeros_like(h)
            for k, idx in groups:
                w = self.block(k)[2]
                update.index_copy_(0, idx, linear(joined.index_select(0, idx), w))
        return h + SCALE * update


class Effective(nn.Module):
    """B7-S shares all weights. B7-E chooses each endpoint by its own element."""

    def __init__(self, arm, elements=ELEMENTS):
        super().__init__()
        self.elements = element_set(elements)
        if arm not in ARMS:
            raise ValueError("Unknown effective charge branch")
        self.arm = arm
        self.count = len(self.elements) if arm == "b7e" else 1
        cols = [ELEMENTS.index(z) for z in self.elements] + list(range(len(ELEMENTS), 24))
        self.register_buffer("columns", torch.tensor(cols), persistent=False)
        self.encoder = PreNormEncoder(4, WIDTH)
        if self.elements != ELEMENTS:
            self.encoder.node = nn.Linear(len(cols), WIDTH)
        self.flow = nn.Sequential(
            nn.Linear(2 * WIDTH + 6, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1, bias=False)
        )
        self.requires_grad_(False)
        self.layers = nn.ModuleList(Message(self.count) for _ in range(DEPTH))

    @classmethod
    def start(cls, arm, weights, seed):
        net = cls(arm).double()
        current = net.state_dict()
        for k in current:
            if not k.startswith("layers."):
                current[k] = weights[k]
        net.load_state_dict(current)
        gen = torch.Generator().manual_seed(seed)
        for layer in net.layers:
            layer.reset_same(gen)
        net.assert_parent(weights)
        if sum(p.numel() for p in net.layers.parameters()) != PER_BLOCK * net.count:
            raise ValueError("Incorrect active parameter count")
        return net

    def assert_parent(self, weights):
        core = {k: v for k, v in self.state_dict().items() if not k.startswith("layers.")}
        expected = {k for k in weights if k.startswith(("encoder.", "flow."))}
        if (
            core.keys() != expected
            or sum(v.numel() for v in core.values()) != CORE
            or any(not torch.equal(v.cpu(), weights[k].cpu()) for k, v in core.items())
            or any(p.requires_grad != k.startswith("layers.") for k, p in self.named_parameters())
        ):
            raise ValueError("Frozen encoder or flow changed")

    def flow_values(self, h, edge, i, j):
        hi, hj = h.index_select(0, i), h.index_select(0, j)
        fwd = self.flow(torch.cat([hi, hj, edge], 1))
        rev = self.flow(torch.cat([hj, hi, edge], 1))
        return (fwd - rev).flatten() * 0.25

    def forward(self, g, *, grouped=False):
        if self.elements != ELEMENTS:
            if not set(g["z"].tolist()) <= set(self.elements):
                raise ValueError("Missing element block")
            g = dict(g, node=g["node"].index_select(1, self.columns))
        h = self.encoder(g)
        cues = context(g)
        i, j = g["pairs"].unbind(1)
        edges = torch.cat((i, j)), torch.cat((j, i))
        mask = g["node"][:, : self.count, None] if self.arm == "b7e" else None
        groups = None
        if grouped and self.arm == "b7e":
            # CPU export. The static training graph always takes the masked route.
            groups = []
            for k, z in enumerate(self.elements):
                indices = torch.where(g["z"] == z)[0]
                if indices.numel():
                    groups.append((k, indices))
        base = self.flow_values(h, g["edge"], i, j)
        for op in self.layers:
            h = op(h, cues, edges, g["degree"], mask, groups)
        delta = self.flow_values(h, g["edge"], i, j) - base
        transfer = base + LIMIT * torch.tanh(delta / LIMIT)
        q = g["formal"].index_add(0, j, transfer).index_add(0, i, -transfer)
        return group_mean(q, g["equivalent"], g["count"])
