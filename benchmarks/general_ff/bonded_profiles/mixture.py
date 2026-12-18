"""A global convex combination in the internal linear basis, before projection."""

import math
import re

from torch import nn

from bonded_profiles import models
from field_response.common import require


class Blend(nn.Module):
    def __init__(self, source, target, fraction):
        super().__init__()
        require(type(fraction) in (float, int) and 0 < fraction < 1, "Invalid joint fraction")
        self.source = source
        self.target = target
        self.fraction = fraction

    def forward(self, *inputs):
        left, _ = self.source(*inputs)
        right, _ = self.target(*inputs)
        return tuple(
            u.double().lerp(v.double(), self.fraction) for u, v in zip(left, right, strict=True)
        ), ()


def networks(folder, proof):
    names = sorted(proof["models"])
    require(
        names and all(re.fullmatch("[a-zA-Z0-9]+[.]pt", k) for k in names),
        "Invalid model names",
    )
    nets = [models.network(folder / k, proof["models"][k]) for k in names]
    weights = proof.get("fractions")
    if weights is None:
        return nets
    require(
        set(weights) == set(names)
        and 1 <= len(names) <= 2
        and all(type(f) in (float, int) and 0 < f <= 1 for f in weights.values())
        and math.isclose(sum(weights.values()), 1, rel_tol=0, abs_tol=1e-12),
        "Invalid mixture",
    )
    if len(names) == 1:
        return nets
    return [Blend(*nets, weights[names[1]]).eval()]
