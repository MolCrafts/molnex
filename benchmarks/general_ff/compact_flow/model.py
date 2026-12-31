"""A small, shared, graph-only redistribution head with a signed bond channel."""

from __future__ import annotations

import torch
from torch import nn

from compact_prior import model as prior
from field_response.common import require
from medium.model import average
from network import group_mean
from routed.message import context

MODES = ("edge_atom", "edge", "rich_atom", "rich", "atom", "bounded", "zero")
WIDTH = prior.COLUMNS
RICH = WIDTH + 24 * 6 + 12 * 24
BOND = 0.125
ATOM = 0.015


def features(g, x, rich):
    i, j = g["pairs"].unbind(1)
    diff = x[i] - x[j]
    if not rich:
        return diff
    node = g["node"]
    neighbors = torch.zeros_like(node).index_add(0, i, node[j]).index_add(0, j, node[i])
    environment = node + neighbors / g["degree"].reshape(-1, 1).clamp_min(1)
    a = node[i, :12, None] * environment[j, None, :]
    b = node[j, :12, None] * environment[i, None, :]
    flags = g["edge"][:, :, None] * (node[i] - node[j])[:, None, :]
    return torch.cat((diff, flags.flatten(1), (a - b).flatten(1)), dim=1)


def field(g, steps, shifts):
    i, j = g["pairs"].unbind(1)
    change = shifts - average(g, shifts)
    local = g["formal"][:, None].expand_as(change).index_add(0, j, steps).index_add(0, i, -steps)
    return group_mean(local + change, g["equivalent"], g["count"])


def learned(w):
    v = torch.as_tensor(w, dtype=torch.double)
    require(torch.isfinite(v).all(), "Nonfinite calibration")
    return nn.Parameter(v.contiguous().clone(), requires_grad=False)


class Flow(prior.Compact):
    """Same B5/B7 and site correction in every arm. No Medium or geometry at inference."""

    def __init__(self, full, arm, site, bond=None, atom=None):
        super().__init__(full, "prior")
        require(arm in MODES, "Unknown redistribution")
        self.arm = arm
        self.site = learned(site)
        self.bond = None if bond is None else learned(bond)
        self.atom = None if atom is None else learned(atom)
        self.rich = arm.startswith("rich")
        with_bond = arm.startswith(("edge", "rich"))
        with_atom = arm.endswith("atom") or arm == "bounded"
        require(
            self.site.shape == (WIDTH + 1, 6)
            and with_bond == (bond is not None)
            and with_atom == (atom is not None),
            "Wrong decomposition",
        )
        if with_bond:
            require(self.bond.shape == (RICH if self.rich else WIDTH, 2), "Bond width")
        if with_atom:
            require(self.atom.shape == (WIDTH + 1, 2), "Atom width")
        self.eval().requires_grad_(False)

    def forward(self, g, *, reference=True):
        require(reference, "Reference graph evaluation only")
        h = self.core.encoder(g)
        b = h
        cues = context(g)
        i, j = g["pairs"].unbind(1)
        ends = torch.cat([i, j]), torch.cat([j, i])
        for layer in self.layers:
            b = layer(b, cues, ends, g["degree"], None)
        base, updated = prior.terms(self.core, g, h, b)
        steps = torch.stack((updated, base), dim=1)
        x = prior.columns(g, h, b)
        if self.bond is not None:
            change = features(g, x, self.rich) @ self.bond
            steps = steps + change.clamp(-BOND, BOND)
        shifts = x.new_zeros((len(x), 2))
        if self.atom is not None:
            shifts = x @ self.atom[:-1] + self.atom[-1]
            if self.arm == "bounded":
                shifts = group_mean(shifts, g["equivalent"], g["count"])
            shifts = shifts.clamp(-ATOM, ATOM)
        p, q = field(g, steps, shifts).unbind(1)
        site = group_mean(x @ self.site[:-1] + self.site[-1], g["equivalent"], g["count"])
        raw = self.sites(h) + site.clamp(-0.25, 0.25)
        return dict(effective=p, physical=self.table(g, q, raw))
