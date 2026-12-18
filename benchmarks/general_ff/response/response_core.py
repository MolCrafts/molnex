"""A static graph readout and a batched differentiable, damped response solve."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

# Experiment 14 always trains the original three arms. R1 is selected
# explicitly by the separate medium-model entry point.
ARMS = ("element", "atom", "context")
R1_ARM = "r1_context"
SITES = (1, 6, 7, 8, 16, 17)
PRIOR = (0.35, 1.2, 1.0, 0.8, 2.7, 2.3)
THOLE = 0.39
LOW, HIGH = 0.03, 4.0
SEED = 137
WIDTH = 64
EPOCHS = 32
CAPS = (512, 1024, 2048, 4096)
CAP = 2048
RATES = (1 / 64, 1 / 512)
CLIP = 1.0
TOL = 1e-8
HIDDEN = {"atom": 24, "context": 256, R1_ARM: 512}


class Readout(nn.Module):
    """Equivalent atoms share the same scalar logit. No positions enter this layer."""

    def __init__(self, arm):
        super().__init__()
        if arm not in (*ARMS, R1_ARM):
            raise ValueError(arm)
        self.arm = arm
        offset = torch.tensor(PRIOR, dtype=torch.double)
        self.bias = nn.Parameter(torch.logit((offset - LOW) / (HIGH - LOW)))
        if arm != "element":
            self.net = nn.Sequential(
                nn.Linear(HIDDEN[arm], WIDTH, dtype=torch.double),
                nn.SiLU(),
                nn.Linear(WIDTH, 1, dtype=torch.double),
            )

    def forward(self, element, avg, features):
        logit = self.bias[element]
        if self.arm != "element":
            logit = logit + 0.25 * self.net(features).squeeze(-1)
        sym = (avg @ logit.unsqueeze(-1)).squeeze(-1)
        return LOW + (HIGH - LOW) * torch.sigmoid(sym)


def system(x, alpha):
    """Return H = I - sqrt(alpha) T sqrt(alpha) and E = sqrt(alpha) U."""
    size = x.size(1)
    delta = x.unsqueeze(2) - x.unsqueeze(1)
    eye = torch.eye(3, dtype=x.dtype, device=x.device)
    off = ~torch.eye(size, device=x.device, dtype=torch.bool)
    distance2 = (delta * delta).sum(-1).masked_fill(~off, 1.0)
    distance3 = distance2 * distance2.sqrt()
    weight = alpha.sqrt()
    pair = weight.unsqueeze(1) * weight.unsqueeze(2)
    s = THOLE * distance3 / pair
    decay = torch.exp(-s)
    f3 = pair * (1 - decay) / distance3
    f5 = 3 * pair * (1 - (1 + s) * decay) / (distance3 * distance2)
    tensor = delta.unsqueeze(-1) * delta.unsqueeze(-2)
    val = f3[..., None, None] * eye - f5[..., None, None] * tensor
    block = torch.where(off[..., None, None], val, eye)
    return (
        block.transpose(2, 3).reshape(-1, 3 * size, 3 * size),
        (weight[..., None, None] * eye).reshape(-1, 3 * size, 3),
    )


def response(x, alpha):
    h, e = system(x, alpha)
    solved, info = torch.linalg.solve_ex(h, e)
    return e.transpose(1, 2) @ solved, info


def errors(p, target, n):
    diff = p - target
    iso = diff.diagonal(dim1=-2, dim2=-1).mean(-1)
    fro2 = diff.square().sum((-1, -2))
    return torch.stack((fro2 / (3 * n * n), iso.square() / (n * n)), dim=-1)


def compute(net, b):
    alpha = net(b["element"], b["avg"], b["features"])
    p, info = response(b["xyz"], alpha)
    terms = errors(p, b["target"], alpha.size(-1)) * b["valid"][:, None]
    return 50 * terms.sum() / b["normalizer"], terms, alpha, p, info


def initialize(arm, device, seed=SEED):
    torch.manual_seed(seed)
    return Readout(arm).to(device)


def optimizer_for(net, total):
    groups = [dict(params=[net.bias], lr=RATES[0])]
    if net.arm != "element":
        groups.append(dict(params=list(net.net.parameters()), lr=RATES[1]))
    opt = torch.optim.Adam(groups, foreach=False)

    def ratio(t):
        if t < 16:
            return (t + 1) / 16
        phase = math.pi * min(1.0, (t - 16) / max(1, total - 16))
        return 0.1 + 0.45 * (1 + math.cos(phase))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, ratio)
    return opt, sched


def step(net, b, optimizer, scheduler):
    optimizer.zero_grad(set_to_none=True)
    objective, terms, alpha, _, info = compute(net, b)
    objective.backward()
    norm = nn.utils.clip_grad_norm_(net.parameters(), CLIP, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return torch.stack(
        (
            objective.detach(),
            *terms.detach().sum(0).unbind(),
            norm.detach(),
            alpha.detach().min(),
            alpha.detach().max(),
            info.abs().max().double(),
        )
    )


def plan(sizes, ids, cap, seed=None):
    """Fixed-shape molecular solves. The graph budget is floor(atom budget / N)."""
    if cap < 1 or cap & (cap - 1):
        raise ValueError("Need a power-of-two atom capacity")
    ids = np.asarray(ids, dtype=np.int64)
    if not len(ids) or np.min(ids) < 0 or np.max(ids) >= len(sizes):
        raise ValueError("Invalid rows")
    lengths = sizes[ids]
    rng = np.random.default_rng(seed)
    blocks = []
    for count in np.unique(lengths):
        n = int(count)
        if n < 1 or n > cap:
            raise ValueError("Molecule exceeds capacity")
        indices = ids[lengths == n]
        if seed is not None:
            rng.shuffle(indices)
        budget = cap // n
        # Balance partial blocks in this bucket, zero contribution from masked lanes.
        for pack in np.array_split(indices, math.ceil(len(indices) / budget)):
            slots = np.full(budget, -1, dtype=np.int64)
            slots[: len(pack)] = pack
            blocks.append((n, slots, len(pack)))
    if seed is not None:
        rng.shuffle(blocks)
    return blocks


class Data:
    def __init__(self, raw, device, allowed):
        keep = [i for i, p in enumerate(raw["part"]) if p in allowed]
        if not keep:
            raise ValueError("Empty split")
        self.device = torch.device(device)
        self.uid = [raw["uid"][i] for i in keep]
        self.part = np.array([raw["part"][i] for i in keep])
        sizes = raw["mask"].sum(1)
        self.sizes = sizes[keep].cpu().numpy()
        self.data = {k: v[keep].to(device) for k, v in raw.items() if isinstance(v, torch.Tensor)}
        if len(set(self.uid)) != len(self.uid) or set(self.part) != set(allowed):
            raise ValueError("Invalid identities or splits")

    def ids(self, part):
        return np.flatnonzero(self.part == part)

    def to_device(self, blocks):
        return [(n, torch.as_tensor(ix, device=self.device), k) for n, ix, k in blocks]

    def batch(self, block, arm):
        n, slots, _ = block
        valid = slots >= 0
        ids = slots.clamp_min(0)
        # Ghosts use the first row of this same bucket, avoiding coincident sites.
        ids = torch.where(valid, ids, ids[0])

        def sites(key):
            return self.data[key][:, :n].index_select(0, ids)

        return dict(
            element=sites("element"),
            avg=self.data["avg"][:, :n, :n].index_select(0, ids),
            features=sites("context" if arm in ("context", R1_ARM) else "node"),
            xyz=sites("xyz"),
            target=self.data["target"].index_select(0, ids),
            valid=valid,
            normalizer=float(n * len(slots)) / 15.0,
        )
