"""Write and reload only the chosen elements, multipole rank and optional deformation head."""

from __future__ import annotations

from pathlib import Path

import torch

from compact_prior import archive
from compact_response import encoder, fit, readout
from field_response.common import require
from nonbonded.identity import digest
from reference import ELEMENTS

SCHEMA = "general-ff.graph-response.131.1"
OFF = "off"


def state_count(net, coefficients):
    n = archive.params(net)
    v = sum(t.numel() for t in net.buffers())
    w = sum(t.size for t in coefficients.values())
    return dict(neural=n, constants=w, buffers=v, combined=n + w)


def select(student, root, elements, rank, variant, mode):
    require(mode in (*fit.ARMS, OFF) and variant in encoder.VARIANTS, "Bad mode")
    net = encoder.Physical(encoder.prior(student), variant, elements, rank, motion=mode != OFF)
    w = {}
    if mode != OFF:
        weights = readout.restore(root)[variant]
        w = {k: v for k, v in weights.items() if k not in fit.ARMS or k == mode}
    return net, w


def write(dest, net, w, mode):
    require(
        not dest.exists() and mode in (*fit.ARMS, OFF) and net.motion == (mode != OFF),
        "Inconsistent model export",
    )
    desc = dict(
        schema=SCHEMA,
        prior=encoder.ARCHIVE,
        fit=readout.FITTED if net.motion else None,
        variant=net.variant,
        elements=list(net.elements),
        rank=net.rank,
        motion=mode,
        budget=state_count(net, w),
    )
    state = {
        k: t.detach().clone(memory_format=torch.contiguous_format)
        for k, t in net.state_dict().items()
    }
    params = {k: torch.from_numpy(v).clone() for k, v in w.items()}
    torch.save(dict(meta=desc, weights=state, projection=params), dest)
    return digest(dest)


def shapes(variant, mode):
    if mode == OFF:
        return {}
    h = 512 if variant == "shared" else 256
    return {"pcs": (h, 32), "center": (h,), "length": (396,), "cosine": (532,), mode: (406,)}


def load(path: Path, token):
    require(token and digest(path) == token, "Unexpected archive")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = payload["meta"]
    mode = meta["motion"]
    motion = mode != OFF
    require(
        meta["schema"] == SCHEMA
        and meta["prior"] == encoder.ARCHIVE
        and meta["fit"] == (readout.FITTED if motion else None)
        and mode in (*fit.ARMS, OFF)
        and sorted(set(meta["elements"])) == meta["elements"]
        and set(meta["elements"]) <= set(ELEMENTS),
        "Wrong compact version",
    )
    model = encoder.Physical(
        archive.skeleton("prior"), meta["variant"], meta["elements"], meta["rank"], motion=motion
    )
    wanted = shapes(meta["variant"], mode)
    values = payload["projection"]
    require(set(wanted) == set(values), "Missing or unrequested motion coefficients")
    for k, shape in wanted.items():
        v = values[k]
        require(
            v.dtype == torch.double and v.shape == shape and torch.isfinite(v).all(),
            "Bad geometry model",
        )
    for k, t in model.state_dict().items():
        loaded = payload["weights"][k]
        require(
            loaded.dtype == t.dtype and loaded.shape == t.shape and torch.isfinite(loaded).all(),
            "Bad weights",
        )
    model.load_state_dict(payload["weights"], strict=True, assign=True)
    model.eval().requires_grad_(False)
    w = {k: v.numpy() for k, v in values.items()}
    require(
        state_count(model, w) == meta["budget"] and meta["budget"]["combined"] <= 1220000,
        "Unaccounted parameters",
    )
    return model, w, meta
