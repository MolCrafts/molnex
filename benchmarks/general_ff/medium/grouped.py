"""An alternate FP64 schedule for the same Medium weights and per-molecule losses.

The host sorts atoms once per batch. Only the eight context layers use this
permutation. Message edge order, geometric labels and both heads keep their
original order, so the model state and optimizer references can be reused.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn.functional import silu

from medium.host_stream import HostBatches
from medium.model import ElementUpdate, Medium
from reference import ELEMENTS
from routed.message import context


def group_atoms(batch):
    """Add a CPU-computed permutation. Include the packer's isolated sink atoms."""
    x = batch["node"]
    if x.device.type != "cpu" or x.ndim != 2 or not len(x) or x.shape[1] != 24:
        raise ValueError("Invalid node batch for grouped elements")
    types = x[:, : len(ELEMENTS)].argmax(dim=1)
    sizes = tuple(torch.bincount(types, minlength=len(ELEMENTS)).tolist())
    order = torch.argsort(types, stable=True)
    inverse = torch.empty_like(order).scatter_(0, order, torch.arange(len(order)))
    return dict(batch, group_sizes=sizes, group_order=order, group_inverse=inverse)


class GroupedBatches(HostBatches):
    def layout(self, batch):
        return group_atoms(batch)


class GroupedElement(ElementUpdate):
    """No repeated weight tiles and no padding between elements."""

    def __init__(self, source):
        nn.Module.__init__(self)
        self.count = source.count
        self.up = source.up
        self.down = source.down

    def forward(self, x, plan):
        if isinstance(plan, list):
            return super().forward(x, plan)
        if len(plan) != self.count or sum(plan) != len(x):
            raise ValueError("Wrong element spans")
        pieces = x.split(plan)
        up = self.up.unbind()
        down = self.down.unbind()
        return torch.cat(
            [silu(pieces[j] @ up[j]) @ down[j] for j, n in enumerate(plan) if n],
            dim=0,
        )


class GroupedMedium(Medium):
    """Wrap a full joint model, preserving parameter identities."""

    def __init__(self, net):
        nn.Module.__init__(self)
        if net.profile != "joint" or net.elements != ELEMENTS:
            raise ValueError("Only the uncut joint training model can be grouped")
        self.profile = net.profile
        self.elements = net.elements
        self.tile = net.tile
        self.register_buffer("columns", net.columns, persistent=False)
        self.core = net.core
        self.backbone = copy.deepcopy(net.backbone, {id(p): p for p in net.backbone.parameters()})
        self.effective = net.effective
        self.physical = net.physical
        for layer in self.backbone.layers:
            layer.element = GroupedElement(layer.element)
        self.train(net.training)

    def forward(self, g, *, reference=False):
        if reference:
            return super().forward(g, reference=True)
        order = g["group_order"]
        inverse = g["group_inverse"]
        inner = {k: g[k].index_select(0, order) for k in ("mask", "owner", "degree")}
        inner.update(n=g["n"], edge=g["edge"], pairs=inverse[g["pairs"]])
        h = self.core.encoder(g)
        base = self.core.transfer(g, h)
        cues = context(g)
        sorted_x = self.backbone(
            h.index_select(0, order), cues.index_select(0, order), inner, g["group_sizes"]
        )
        x = sorted_x.index_select(0, inverse)
        return {
            "effective": self.effective(x, g, h, base, cues, self.core),
            "physical": self.physical(x, g, h, base),
        }
