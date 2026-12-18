"""Load the required R1 elements, moments and optional short-range head, once per graph."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

import chemistry
from axes import recipes
from chemistry import mapped_mol
from medium import shards
from native_release import export, finite, weights
from native_release.pins import SEALED
from native_tables import inference
from nonbonded.identity import parse, read
from nonbonded.induction import THOLE, alpha
from nonbonded.pair_export import MASS
from train import load_weights

SPEC = "af6f3ea8deb26171370b9e222dc4de553aed1103c9d4e661af3c8deb49e6b419"
R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
READOUT = SEALED["27A"]
READOUTS = {k: SEALED[k] for k in ("27A", "30A", *weights.FIXED_RANK) if SEALED.get(k)}
SETTINGS = {"permanent_rank", "penetration", "polarization", "short_range"}


def profile(req):
    if finite.gas_window(req) is None:
        return {}
    if type(req.get("steps")) is not int or req["steps"] != 0:
        raise ValueError("Gas profiles are for single points only")
    return {"profile": req["profile"]}


def flags(req):
    if not isinstance(req, dict) or set(req) != (
        SETTINGS | {"molecules", "steps"} | set(profile(req))
    ):
        raise ValueError("Use explicit permanent_rank, penetration, polarization and short_range")
    rank = req["permanent_rank"]
    if (
        type(rank) is not int
        or rank not in (0, 1, 2)
        or type(req["penetration"]) is not bool
        or type(req["polarization"]) is not bool
        or not isinstance(req["short_range"], str)
        or req["short_range"] not in ("off", *READOUTS)
    ):
        raise ValueError("Unsupported physical settings")
    if weights.FIXED_RANK.get(req["short_range"], rank) != rank:
        raise ValueError("This short-range readout requires permanent_rank=2")
    if req["short_range"] == "off" and req["steps"] != 0:
        raise ValueError("No time integration without repulsion and dispersion")
    if req["short_range"] in READOUTS and not req["penetration"]:
        raise ValueError("The fitted short-range terms require charge penetration")
    return {k: req[k] for k in sorted(SETTINGS)}


def decode(req):
    cfg = flags(req)
    items = finite.decode(
        dict(
            mode="mutual" if req["polarization"] else "static",
            molecules=req["molecules"],
            steps=req["steps"],
            **profile(req),
        )
    )
    unique = dict.fromkeys(s for s, _ in items.values())
    for s in unique:
        if chemistry.distance_matrix(mapped_mol(s)).max() > 3:
            raise ValueError("Internal exclusions require a graph diameter at most three")
    elements = sorted({z for s in unique for z in parse(s)["z"]})
    return cfg, items, elements


def plan(root, cfg, elements):
    if flags(dict(cfg, steps=0, molecules=[])) != cfg:
        raise ValueError("Invalid settings")
    if not elements or sorted(set(elements)) != list(elements) or not set(elements) <= set(MASS):
        raise ValueError("Unsupported elements")
    book = read(root / "b8m/manifest.json", R1)
    rank = cfg["permanent_rank"]
    profile = ("point", "dipole", "quadrupole")[rank]
    selected = set(shards.names(elements, profile))
    if cfg["penetration"]:
        selected.update(shards.names(elements, "cloud"))
    mode = "mutual" if cfg["polarization"] else "static"
    files = {"b8m/manifest.json": R1}
    extra = {}
    version = cfg["short_range"]
    if version in READOUTS:
        selected.add("effective.pt")
        extra = weights.matched(root, version, mode, rank)
        if extra["signed"] != READOUTS[version]:
            raise ValueError("Wrong release")
        files.update(extra["files"])
    tables = book["files"]
    files.update({"b8m/" + p: tables[p]["sha256"] for p in sorted(selected)})
    return dict(
        model="B8-M R1",
        spec=SPEC,
        elements=list(elements),
        mode=mode,
        settings=cfg,
        base=R1,
        short_range=extra.get("signed"),
        arm=extra.get("arm"),
        width=extra.get("width"),
        files=files,
        full_r1_parameters=book["parameters"],
        retained_r1_parameters=sum(tables[p]["parameters"] for p in selected),
        retained_r1_tensor_files_bytes=sum(tables[p]["bytes"] for p in selected),
    )


def skeleton(cfg, elements):
    rank = cfg["permanent_rank"]
    if cfg["penetration"]:
        model = shards.skeleton(elements, "physical" if rank == 2 else "cloud")
        if rank == 1:
            # The original density head emits [width, mux, muz, Q0, Q2, Qxz].
            # Create only the selected output rows, then use strict shard loading.
            head = model.physical
            with torch.device("meta"):
                head.scales = torch.empty(3, dtype=torch.double)
                for block in (head.sites, head.residual):
                    block[-1] = nn.Linear(block[-1].in_features, 3, dtype=torch.double)
    else:
        model = shards.skeleton(elements, ("point", "dipole", "quadrupole")[rank])
    if cfg["short_range"] in READOUTS:
        model.effective = shards.skeleton(elements, "effective").effective
    return model


def load(root, info):
    cfg = info["settings"]
    if plan(root, cfg, info["elements"]) != info:
        raise ValueError("Invalid readout selection")
    parts = {
        p.name: load_weights(p, "cpu")
        for p, name, _ in inference.checked_files(root, info)
        if name.endswith(".pt")
    }
    net = shards.assemble(skeleton(cfg, info["elements"]), parts)
    if sum(p.numel() for p in net.parameters()) != info["retained_r1_parameters"]:
        raise ValueError("Loaded parameter count mismatch")
    if not info["short_range"]:
        return net, None, None
    return net, *weights.readout(root, dict(info, version=cfg["short_range"]))


@torch.inference_mode()
def evaluate(items, loaded, selection):
    cfg = selection["settings"]
    net, w, transform = loaded
    rank = cfg["permanent_rank"]
    count = (0, 2, 5)[rank]
    observed, states = {}, {}
    for s in dict.fromkeys(s for s, _ in items.values()):
        info, g, ties, result, hidden = inference.evaluate_graph(s, net)
        physical = result["physical"]
        n = len(info["z"])
        if rank:
            c = physical["coefficients"].numpy()
            if c.shape != (n, count) or not np.isfinite(c).all():
                raise ValueError("Missing permanent multipoles")
            axes = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
            observed[s] = dict(coeff=c.tolist(), recipe=axes.tolist())
        else:
            observed[s] = {}
        if w is not None:
            states[s] = inference.describe(s, info, ties, result, hidden)
        else:
            table = {k: info[k] for k in ("z", "smiles", "net", "bonds")}
            table["q"] = physical["charge"].numpy().tolist()
            if cfg["penetration"]:
                core, grid = inference.density(info["z"], physical)
                table.update(core=core.tolist(), grid=grid.tolist())
            if cfg["polarization"]:
                table.update(alpha=alpha(table, "element").tolist(), thole=THOLE)
            states[s] = table
    if w is None:
        base = {k: dict(states[s]) for k, (s, _) in items.items()}
    else:
        base = export.specialize(
            items, states, selection["mode"], w, transform, False, dinitrogen=True
        )
    return {k: dict(base[k], **observed[s]) for k, (s, _) in items.items()}, len(observed)
