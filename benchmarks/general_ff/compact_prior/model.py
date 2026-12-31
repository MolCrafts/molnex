"""A shared prior and two alternative graph-only replacements of the eight R1 context layers."""

from __future__ import annotations

import torch
from torch import nn

from field_response.common import require
from medium.model import average
from network import group_mean
from routed.message import LIMIT, context

COLUMNS = 256 + 256 + 24
BASE = 1201926


def transfer(g, step):
    i, j = g["pairs"].unbind(1)
    q = g["formal"].index_add(0, j, step).index_add(0, i, -step)
    return group_mean(q, g["equivalent"], g["count"])


def terms(core, g, h, b):
    base = core.transfer(g, h)
    updated = base + LIMIT * torch.tanh((core.transfer(g, b) - base) / LIMIT)
    return base, updated


def tap(full, g):
    activations = {}

    def capture(name):
        def hook(module, args, v):
            activations[name] = v

        return hook

    calls = [(full.core.encoder, "h"), (full.backbone, "state"), (full.effective.layers[-1], "b")]
    handles = [m.register_forward_hook(capture(name)) for m, name in calls]
    try:
        out = full(g, reference=True)
    finally:
        for item in handles:
            item.remove()
    return out, activations


def columns(g, h, b):
    return torch.column_stack((h, b, g["node"]))


def reference(full, g):
    y, r = tap(full, g)
    h, x, b = r["h"], r["state"], r["b"]
    base, updated = terms(full.core, g, h, b)
    local = 0.25 * torch.tanh(full.physical.residual(x))
    targets = torch.column_stack(
        (
            x,
            y["effective"] - transfer(g, updated),
            y["physical"]["charge"] - transfer(g, base),
            group_mean(local, g["equivalent"], g["count"]),
        )
    )
    return columns(g, h, b), targets


class Compact(nn.Module):
    """Never owns the Medium backbone. The original model can be released after construction."""

    def __init__(self, full, kind, weights=None):
        super().__init__()
        require(kind in ("prior", "latent", "direct"), "Invalid projection")
        require((kind == "prior") == (weights is None), "Missing or unexpected projection")
        self.kind = kind
        self.core = full.core
        self.layers = full.effective.layers
        if kind == "latent":
            self.delta = full.effective.delta
            self.physical = full.physical
        else:
            self.sites = full.physical.sites
            for k in ("prior", "slots", "order", "scales", "core_adjust"):
                self.register_buffer(k, getattr(full.physical, k))
        if kind != "prior":
            w = torch.as_tensor(weights, dtype=torch.double)
            require(
                w.shape == (COLUMNS + 1, 512 if kind == "latent" else 8)
                and torch.isfinite(w).all(),
                "Invalid projection",
            )
            self.transform = nn.Linear(COLUMNS, w.shape[1], dtype=torch.double)
            self.transform.weight = nn.Parameter(w[:-1].T.contiguous(), requires_grad=False)
            self.transform.bias = nn.Parameter(w[-1].clone(), requires_grad=False)
        self.eval().requires_grad_(False)

    def table(self, g, q, raw):
        raw = group_mean(raw, g["equivalent"], g["count"]) * self.scales
        z = g["z"]
        last = self.slots.index_select(0, z)[:, None] - 1
        inner = self.order[None] < last
        outer = self.order[None] == last
        source = self.prior.index_select(0, z)
        adj = 0.05 * torch.tanh(self.core_adjust).index_select(0, z) * inner[:, :, None]
        core = source[:, :, 0] * torch.exp(adj[:, :, 0]) * inner
        valence = z - q - core.sum(1)
        population = core + outer * valence[:, None]
        width = source[:, :, 1] * torch.exp(adj[:, :, 1] + outer * raw[:, :1].clamp(-1.5, 1.5))
        return dict(
            charge=q,
            coefficients=raw[:, 1:],
            shell_population=population,
            shell_inverse_width=width,
            valence=valence,
        )

    def forward(self, g, *, reference=True):
        require(reference, "Compact evaluation uses the CPU reference path")
        h = self.core.encoder(g)
        b = h
        cues = context(g)
        i, j = g["pairs"].unbind(1)
        ends = torch.cat([i, j]), torch.cat([j, i])
        for layer in self.layers:
            b = layer(b, cues, ends, g["degree"], None)
        base, updated = terms(self.core, g, h, b)
        if self.kind != "prior":
            x = self.transform(columns(g, h, b))
        if self.kind == "latent":
            return dict(effective=self.delta(x, g, updated), physical=self.physical(x, g, h, base))
        q, p = transfer(g, base), transfer(g, updated)
        raw = self.sites(h)
        if self.kind == "direct":
            corr = group_mean(x, g["equivalent"], g["count"])
            shift = corr[:, :2] - average(g, corr[:, :2])
            p = p + shift[:, 0]
            q = q + shift[:, 1]
            raw = raw + corr[:, 2:].clamp(-0.25, 0.25)
        return dict(effective=p, physical=self.table(g, q, raw))
