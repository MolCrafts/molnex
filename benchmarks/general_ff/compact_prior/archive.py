"""Materialize strict stand-alone CPU models for the compression diagnostics.

A skeleton on the meta device has shape metadata only. Opening a compact archive
does not read the teacher, the calibration panel or any deleted channels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from compact_prior import model, review
from compression import activations as act
from compression import prune
from field_response.common import require
from medium import shards
from nonbonded.identity import digest
from reference import ELEMENTS

PLAN = "d37566ea4ad0abe889513987bc422eab368496547db4d92aad142e1f5eb91d63"
SIZES = dict(
    full=37689356, both128=20908044, both32=8322060, prior=1201926, direct=1206222, latent=2139148
)
SCHEMA = "general-ff.127.v1"


def params(m):
    return sum(v.numel() for v in m.parameters())


def candidates(source, base, root):
    teacher = act.model(base)
    yield "full", teacher
    plan = prune.load(source, PLAN)
    for key in ("both128", "both32"):
        yield key, prune.resize(teacher, plan, *prune.TRIALS[key])
    for key, w in dict(prior=None, **review.chosen(root)).items():
        yield key, model.Compact(teacher, key, w)


def skeleton(key):
    require(key in SIZES, "Unknown architecture")
    full = shards.skeleton(ELEMENTS, "joint")
    if key in ("prior", "latent", "direct"):
        projection = (
            None if key == "prior" else np.zeros((model.COLUMNS + 1, 512 if key == "latent" else 8))
        )
        return model.Compact(full, key, projection)
    if key != "full":
        rank, mid, _ = prune.TRIALS[key]
        with torch.device("meta"):
            for l in full.backbone.layers:
                l.element.up = nn.Parameter(
                    torch.empty(len(ELEMENTS), 512, rank, dtype=torch.double)
                )
                l.element.down = nn.Parameter(
                    torch.empty(len(ELEMENTS), rank, 512, dtype=torch.double)
                )
                l.mixing[0] = nn.Linear(512, mid, dtype=torch.double)
                l.mixing[2] = nn.Linear(mid, 512, dtype=torch.double)
    return full


def write(path, kind, net):
    require(params(net) == SIZES[kind] and not net.training, "Unrecognized model")
    state = {
        k: v.detach().cpu().clone(memory_format=torch.contiguous_format)
        for k, v in net.state_dict().items()
    }
    torch.save(dict(schema=SCHEMA, model=kind, r1=act.R1, weights=state), path)
    return digest(path)


def load(path, kind, stamp):
    require(isinstance(path, Path) and stamp and digest(path) == stamp, "Changed weights")
    value = torch.load(path, weights_only=True, map_location="cpu")
    require(
        value["schema"] == SCHEMA and value["model"] == kind and value["r1"] == act.R1,
        "Model identity",
    )
    net = skeleton(kind)
    weights = value["weights"]
    require(params(net) == SIZES[kind], "Parameter count")
    for k, v in net.state_dict().items():
        w = weights[k]
        require(
            w.dtype == v.dtype and w.shape == v.shape and torch.isfinite(w).all(), f"Bad tensor {k}"
        )
    net.load_state_dict(weights, strict=True, assign=True)
    net = net.eval().requires_grad_(False)
    require(
        all(t.device.type == "cpu" for t in [*net.parameters(), *net.buffers()]),
        "Uninitialized model",
    )
    return net
