"""Select an element union and one physical readout, then export graph-only coefficients."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from field_response.common import digest, read, require, save
from medium import batch, shards
from permanent_export.topology import GAMMA, R1, provenance

MARKER = "6a8e0224cdd7169b77aaba6fe64df1f250a8a463f32592f6252d7214f7e8c432"


@dataclass(frozen=True)
class Source:
    model: Path
    extra: Path

    def path(self, name):
        return self.extra / name if name == "nh2.json" else self.model / name


def plan(top, source):
    book = read(source.model / "b8m/manifest.json", R1)
    files = {"b8m/manifest.json": R1, "b8m/manifest.sha256": MARKER}
    parameters = 0
    size = 0
    for name in shards.names(top.elements, top.profile):
        item = book["files"][name]
        files["b8m/" + name] = item["sha256"]
        parameters += item["parameters"]
        size += item["bytes"]
    if top.enabled:
        files["nh2.json"] = GAMMA
    require(parameters == shards.counts(top.elements, top.profile), "Wrong R1 subnetwork")
    return dict(
        provenance=provenance(top),
        elements=top.elements,
        branch=top.profile,
        graphs=len(top.templates),
        r1_parameters=parameters,
        full_r1_parameters=book["parameters"],
        r1_weight_bytes=size,
        extra_parameters=513 if top.enabled else 0,
        files=files,
    )


def copy_subset(source, info, dest):
    for name, token in info["files"].items():
        src = source.path(name)
        out = dest / name
        require(not src.is_symlink() and digest(src) == token, "Changed source " + name)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        require(digest(out) == token, "Changed weight " + name)
    save(dest / "selection.json", info)


def restore(top, source, info):
    require(info == plan(top, source), "Plan differs from requested topology")
    require(digest(source.model / "b8m/manifest.sha256") == MARKER, "Wrong manifest marker")
    model, meta = shards.load(source.model / "b8m", top.elements, top.profile, expected_hash=R1)
    correct = {k[4:]: v for k, v in info["files"].items() if k.endswith(".pt")}
    require(
        meta["used"] == correct
        and info["r1_parameters"] == meta["retained"]
        and info["r1_weight_bytes"] == meta["bytes"],
        "Unexpected R1 files",
    )
    extra = None
    if top.enabled:
        data = read(source.path("nh2.json"), GAMMA)
        extra = np.asarray(data["coefficients"], dtype=np.float64)
        require(
            extra.shape == (513,) and np.isfinite(extra).all() and data["base"] == R1,
            "Wrong C readout",
        )
    return model, extra


def record(template, out, state, extra):
    g = template.graph
    require(set(out) == {"physical"}, "Unexpected output")
    pred = out["physical"]
    required = {"charge", "coefficients"} if template.recipe else {"charge"}
    require(set(pred) == required, "Unrequested head")
    row = dict(z=g["z"].tolist(), bonds=g["pairs"].tolist(), q=pred["charge"].tolist())
    if template.recipe:
        row.update(recipe=template.recipe, coeff=pred["coefficients"].tolist())
    if template.sites:
        require(extra is not None and state is not None, "Missing NH2 head")
        h = state[[s.nitrogen for s in template.sites]].numpy()
        amplitude = extra[0] + (h / np.sqrt(512)) @ extra[1:]
        require(np.isfinite(amplitude).all(), "Invalid NH2 amplitude")
        row.update(
            sites=[list(s) for s in template.sites], gamma=np.clip(amplitude, -0.5, 0.5).tolist()
        )
    return row


@torch.inference_mode()
def predict(top, model, extra):
    require(
        model.profile == top.profile
        and list(model.elements) == top.elements
        and (extra is not None) == top.enabled,
        "Subnetwork mismatch",
    )
    rows = {}
    pairs = list(top.templates.items())
    start = 0
    calls = 0
    for graphs in batch.blocks([t.graph for _, t in pairs], batch.ATOM_LIMIT):
        entries = pairs[start : start + len(graphs)]
        hidden = []
        hook = None
        if any(t.sites for _, t in entries):
            hook = model.backbone.register_forward_hook(
                lambda mod, args, v: hidden.append(v.detach())
            )
        try:
            outputs = batch.forward_batch(model, graphs)
        finally:
            if hook is not None:
                hook.remove()
        calls += 1
        if hook is not None:
            sizes = [len(t.graph["z"]) for _, t in entries]
            require(
                len(hidden) == 1 and hidden[0].shape == (sum(sizes), 512),
                "Unexpected graph features",
            )
            states = hidden[0].split(sizes)
        else:
            states = [None] * len(graphs)
        for (k, t), out, h in zip(entries, outputs, states, strict=True):
            rows[k] = record(t, out, h, extra)
        start += len(entries)
    require(start == len(top.templates) == len(rows), "Missing graph output")
    return dict(
        origin=provenance(top),
        topology=top.record(),
        tables=rows,
        graph_evaluations=len(rows),
        batches=calls,
        network_calls_per_step=0,
    )
