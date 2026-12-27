"""Graph-only permanent electrostatics. No network is evaluated in MD.

The parameter table owns local coefficients. The geometry-dependent basis
transforms them when computing an ESP or projecting them to point charges.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import silu

from axes import differentiable_moments
from network import GraphEncoder, group_mean
from packed import NATIVE_CACHE, Dataset, sha
from reference import COULOMB, DEBYE, ELEMENTS

DENSITY = "b1dfd94f04dae5172b62a2f49e1c675af0b2bd89576055f3df527790f68f64cc"
NATIVE_DENSITY = "79f08acfb4be749be8e53082cfff009a67733f6cf305d129842278bb40a7bb72"
METRICS = ("esp", "dipole", "charge", "dipole_atom", "quadrupole_atom", "log_width", "core")
# Typical error scales, fixed before fitting the permanent model.
WEIGHTS = (1 / 2, 1 / 1.0, 1 / 0.075, 1 / 0.05, 1 / 0.08, 1 / 0.06, 1 / 0.1)


class DensityDataset(Dataset):
    def __init__(self, root, device):
        super().__init__(root / "cache", device, extra=True, use_gram=False)
        p = root / "density"
        parent = sha(root / "cache/manifest.json")
        required = NATIVE_DENSITY if parent == NATIVE_CACHE else DENSITY
        if sha(p / "manifest.json") != required:
            raise ValueError("Changed geometry cache")
        info = json.loads((p / "manifest.json").read_text())
        if info["parent"] != parent or list(info["blocks"]) != list(self.book["blocks"]):
            raise ValueError("Mismatched cache")
        from recorded_sources import sources_for

        producer = sources_for(p / "manifest.json")
        if required == NATIVE_DENSITY and info["extension"] != self.book["extension"]:
            raise ValueError("Mismatched MolPy runtime")
        for f, expected in info["source"].items():
            if producer(Path(__file__).with_name(f)) != expected:
                raise ValueError("Rebuild geometry cache")
        arrays = {k: [] for k in ("axes", "frame_mask", "recipe", "probes")}
        for name, digest in info["blocks"].items():
            if sha(p / name) != digest:
                raise ValueError(f"Invalid geometry block {name}")
            block = torch.load(p / name, map_location="cpu", weights_only=True)
            for k in arrays:
                arrays[k].append(block[k])
        self.prior = info["elements"]
        self.keys += ("axes", "frame_mask")
        self.recipe = torch.cat(arrays.pop("recipe"))
        for k, vs in arrays.items():
            self.data[k] = torch.cat([*vs, torch.zeros_like(vs[0][:1])]).to(device)

    def batch(self, ids, cap):
        b = super().batch(ids, cap)
        b["probes"] = self.data["probes"].index_select(0, ids)
        return b


class PreNormEncoder(GraphEncoder):
    """The same mean aggregation as the control, with residual stream normalization."""

    def __init__(self, layers, width):
        super().__init__(layers, width)
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.final = nn.LayerNorm(width)

    def forward(self, g):
        h = silu(self.node(g["node"]))
        i, j = g["pairs"].unbind(1)
        send, receive = torch.cat([i, j]), torch.cat([j, i])
        both = torch.cat([g["edge"], g["edge"]])
        for norm, message, mix in zip(self.norm, self.message, self.mix, strict=True):
            y = norm(h)
            sent = silu(message(torch.cat([y.index_select(0, send), both], 1)))
            mean = torch.zeros_like(h).index_add(0, receive, sent) / g["degree"][:, None]
            h = h + silu(mix(torch.cat([y, mean], 1)))
        return self.final(h)


class Permanent(nn.Module):
    """Predict charge independently of shells and local moment coefficients."""

    def __init__(self, prior, layers=4, width=256):
        super().__init__()
        self.encoder = PreNormEncoder(layers, width)
        self.flow = nn.Sequential(
            nn.Linear(2 * width + 6, width), nn.SiLU(), nn.Linear(width, 1, bias=False)
        )
        self.sites = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 6))
        nn.init.zeros_(self.flow[-1].weight)
        nn.init.zeros_(self.sites[-1].bias)
        nn.init.normal_(self.sites[-1].weight, std=0.01)
        table = torch.zeros(max(ELEMENTS) + 1, 5, 2, dtype=torch.float64)
        table[:, :, 1] = 1
        slots = torch.ones(len(table), dtype=torch.long)
        for num, row in prior.items():
            z = int(num)
            table[z, :, 0] = torch.as_tensor(row["pop"], dtype=torch.float64)
            table[z, :, 1] = torch.as_tensor(row["width"], dtype=torch.float64)
            slots[z] = row["slots"]
        self.register_buffer("prior", table)
        self.register_buffer("slots", slots)
        self.register_buffer("order", torch.arange(5))
        self.register_buffer(
            "scales", torch.tensor([0.1, 0.08, 0.08, 0.12, 0.08, 0.06], dtype=torch.double)
        )
        self.core_adjust = nn.Parameter(torch.zeros_like(table))

    def charges(self, g, h):
        i, j = g["pairs"].unbind(1)
        hi, hj = h.index_select(0, i), h.index_select(0, j)
        f = self.flow(torch.cat([hi, hj, g["edge"]], 1))
        r = self.flow(torch.cat([hj, hi, g["edge"]], 1))
        transfer = (f - r).flatten() * 0.25
        q = g["formal"].index_add(0, j, transfer).index_add(0, i, -transfer)
        return group_mean(q, g["equivalent"], g["count"])

    def direct(self, g):
        return self.charges(g, self.encoder(g))

    def forward(self, g):
        h = self.encoder(g)
        q = self.charges(g, h)
        raw = group_mean(self.sites(h), g["equivalent"], g["count"]) * self.scales
        z = g["z"]
        last = self.slots.index_select(0, z)[:, None] - 1
        inner = self.order[None] < last
        outer = self.order[None] == last
        reference = self.prior.index_select(0, z)
        adj = 0.05 * torch.tanh(self.core_adjust).index_select(0, z) * inner[:, :, None]
        core_pop = reference[:, :, 0] * torch.exp(adj[:, :, 0]) * inner
        valence = z - q - core_pop.sum(1)
        pop = core_pop + outer * valence[:, None]
        width = reference[:, :, 1] * torch.exp(adj[:, :, 1] + outer * raw[:, :1].clamp(-1.5, 1.5))
        return dict(
            charge=q,
            coefficients=raw[:, 1:],
            shell_population=pop,
            shell_inverse_width=width,
            valence=valence,
        )


def lab_parameters(pred, z, axes, frame_mask):
    mu, theta = differentiable_moments(pred["coefficients"], axes, frame_mask)
    return dict(
        core=z.to(mu.dtype),
        shell_population=pred["shell_population"],
        shell_inverse_width=pred["shell_inverse_width"],
        dipole=mu,
        quadrupole=theta,
    )


def residual_potential(b, pred, dmu, dtheta):
    """Difference of two Slater densities on fixed probe points, factorized by site."""
    delta = b["probes"].index_select(0, b["owner"]) - b["x"][:, None, :]
    distance = delta.norm(dim=-1).clamp_min(1e-5)
    unit = delta / distance[:, :, None]

    def penetration(pop, k):
        kr = distance[:, :, None] * k[:, None, :]
        return (pop[:, None, :] * (1 + 0.5 * kr) * torch.exp(-kr)).sum(-1)

    radial = (
        (pred["charge"] - b["q"])[:, None]
        + penetration(pred["shell_population"], pred["shell_inverse_width"])
        - penetration(b["pop"], b["width"])
    )
    dip = (unit * dmu[:, None, :]).sum(-1)
    quad = (torch.bmm(unit, dtheta) * unit).sum(-1)
    return COULOMB * ((radial + (dip + quad / distance) / distance) / distance)


def scores(b, pred):
    mu, theta = differentiable_moments(pred["coefficients"], b["axes"], b["frame_mask"])
    dmu, dtheta = mu - b["mu"], theta - b["theta"]
    q = pred["charge"]
    dq = q - b["q"]
    val = b["shell_count"] - 1
    err_k = torch.log(pred["shell_inverse_width"] / b["width"])
    width = err_k.gather(1, val[:, None]).flatten()
    core = torch.arange(5, device=q.device)[None] < val[:, None]
    dp = (pred["shell_population"] - b["pop"]) / b["pop"].clamp_min(0.1)
    err_core = ((dp.square() + err_k.square()) * core).sum(1)
    terms = torch.stack(
        [
            dq.square(),
            dmu.square().sum(1),
            dtheta.square().sum((1, 2)),
            width.square(),
            err_core,
        ],
        dim=1,
    )

    def reduce(v):
        return v.new_zeros((len(b["n"]), v.size(1))).index_add(
            0, b["owner"], v * b["mask"][:, None]
        )

    atom = (reduce(terms) / b["n"].clamp_min(1)[:, None] + 1e-12).sqrt()
    dp_mol = reduce(dq[:, None] * b["x"] + dmu)
    dipole = torch.linalg.vector_norm(dp_mol, dim=1) * DEBYE
    esp = reduce(residual_potential(b, pred, dmu, dtheta)).square().mean(1).clamp_min(1e-12).sqrt()
    return torch.cat([esp[:, None], dipole[:, None], atom], 1)


def objective(net, b, weights):
    pred = net(b)
    metrics = scores(b, pred)
    live = b["n"] > 0
    loss = ((metrics @ weights) * live).sum() / live.sum()
    # Disallow unphysical electron populations. Export rejects them independently.
    penalty = (torch.relu(0.05 - pred["valence"]).square() * b["mask"]).sum() / live.sum()
    return loss + 10 * penalty, metrics, pred
