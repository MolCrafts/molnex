"""Frozen permanent network with a zero-sum correction for molecular ions.

No coordinates, target charges, density or external fields enter the correction.
The same weights and graph produce one table for all conformations.
"""

from __future__ import annotations

import torch
from torch import nn

from network import group_mean
from permanent import Permanent

PARENT = "8b1488f0c6e427ec9216b37b746808acb73829989154f6338dd2c6ee4267f1f2"
ION_PANEL = "8d468c754c67bc71df769fc855de3f5cf99c1b19e6716e3943d42608aae9bd33"


class IonCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(256, 32), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(256 + 24 + 16 + 4 + 32, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 1, bias=False),
        )
        nn.init.zeros_(self.head[-1].weight)

    def forward(self, g, h, q):
        formal = g["formal"]
        if "owner" in g:
            owner = g["owner"]
            mask = g["mask"]
            size = g["n"].to(q.dtype).clamp_min(1)
        else:
            owner = torch.zeros_like(g["z"])
            mask = torch.ones_like(owner, dtype=torch.bool)
            size = q.new_full((1,), len(q))

        def mean(values):
            sums = values.new_zeros(len(size), values.size(1)).index_add(
                0, owner, values * mask[:, None]
            )
            return (sums / size[:, None]).index_select(0, owner)

        signed = torch.stack([formal, formal.abs()], dim=1)
        local = signed
        signals = []
        i, j = g["pairs"].unbind(1)
        src, dst = torch.cat([i, j]), torch.cat([j, i])
        for _ in range(8):
            received = torch.zeros_like(local).index_add(0, dst, local.index_select(0, src))
            local = 0.5 * (local + received / g["degree"][:, None])
            signals.append(local)
        n = size.index_select(0, owner)
        # Derive the gate from the formal input, never the expected training net.
        net = formal.new_zeros(len(size)).index_add(0, owner, formal * mask).index_select(0, owner)
        features = torch.stack([q, net, net / n, n / 32], dim=1)
        x = torch.cat([h, g["node"], *signals, features, mean(self.context(h))], dim=1)
        shift = 0.15 * torch.tanh(0.15 * self.head(x))
        shift = group_mean(shift, g["equivalent"], g["count"])
        delta = (shift - mean(shift)).flatten()
        return torch.where((net != 0) & mask, q + delta, q)


class IonicPermanent(Permanent):
    def __init__(self, prior):
        super().__init__(prior)
        self.requires_grad_(False)
        self.correction = IonCorrection()

    def charges(self, g, h):
        return self.correction(g, h, super().charges(g, h))

    def assert_parent(self, weights):
        frozen = {k: v for k, v in self.state_dict().items() if not k.startswith("correction.")}
        if frozen.keys() != weights.keys() or not all(
            torch.equal(v.cpu(), weights[k].cpu()) for k, v in frozen.items()
        ):
            raise ValueError("Frozen parent changed")

    @classmethod
    def start(cls, state):
        if state["arm"] != "b5" or state["step"] != 82816:
            raise ValueError("Expected B5x")
        model = cls(state["prior"]).double()
        data = model.state_dict()
        data.update(state["weights"])
        model.load_state_dict(data)
        model.assert_parent(state["weights"])
        return model
