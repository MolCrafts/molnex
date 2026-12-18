"""Choose one permanent rank, a conserved cloud readout and only needed R1 shards."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from axes import recipes
from cloud_fit import sites
from medium import shards
from native_rank import selection as base
from native_tables import inference
from nonbonded.identity import digest, read
from static_cloud.lookup import graph
from train import load_weights

SPEC = "e57de27e110141c418c8552f1ca197c5e3982aa879031d6c4dc893ebcef817e2"
PROJECTION = "f0503e492865997c683ab02f640fa76c5e620e60ac3ef1fdbf9e9e95358c2d1e"
SIGNED = "ed10b81f6de3f6b89ec65f966c247870a121f1c9b0652e17f8af6fb9b45dcb6c"


def settings(rank):
    if type(rank) is not int or rank not in range(3):
        raise ValueError("Expected permanent_rank of 0, 1 or 2")
    return dict(permanent_rank=rank, penetration=True, polarization=False, short_range="off")


def origin():
    return dict(base=base.R1, sites=digest(Path(sites.__file__)), projection=PROJECTION)


def branch(rank, group):
    settings(rank)
    if group not in ("old", "joint"):
        raise ValueError("Unknown training domains")
    return f"r{rank}_{group}"


def plan(root, elements, rank, group="joint"):
    k = branch(rank, group)
    if not SIGNED:
        raise ValueError("Static readout not frozen")
    seal = read(root / "72A/manifest.json", SIGNED)
    arm = seal["choice"][k]
    meta = seal["tables"][arm]
    allowed = seal["origin"]["development"]
    columns = 1 if "_k_" in arm else 2
    if (
        seal["task"] != "72A"
        or seal["protocol"] != SPEC
        or seal["origin"] != dict(origin(), development=allowed)
        or seal["projection"] != PROJECTION
        or set(allowed) != set(seal["choice"])
        or type(allowed[k]) is not bool
        or arm not in (f"r{rank}_k_{group}", f"r{rank}_qk_{group}")
        or meta["step"] not in range(256, 8193, 256)
        or meta["shape"] != [256, columns]
    ):
        raise ValueError("Wrong cloud readout")
    cfg = settings(rank)
    info = base.plan(root, cfg, elements)
    item = read(root / "b8m/manifest.json", base.R1)["files"]["effective.pt"]
    info["files"].update(
        {
            "b8m/effective.pt": item["sha256"],
            "72A/manifest.json": SIGNED,
            "72A/projection.npz": PROJECTION,
            f"72A/{arm}.npy": meta["sha256"],
        }
    )
    info["retained_r1_parameters"] += item["parameters"]
    info["retained_r1_tensor_files_bytes"] += item["bytes"]
    info.update(
        spec=SPEC,
        static_readout=SIGNED,
        arm=arm,
        width=256,
        group=group,
        step=meta["step"],
        extra_readout_parameters=256 * columns,
        graph_specific_columns=True,
        development_recommendation=allowed[k],
        purpose="permanent electrostatics only",
    )
    return info


def models(root, elements, rank, fragments):
    cfg = settings(rank)
    book = read(root / "b8m/manifest.json", base.R1)["files"]

    @lru_cache(maxsize=2)
    def view(z):
        if not z or tuple(sorted(set(z))) != z or not set(z) <= set(elements):
            raise ValueError("Graph beyond selected element union")
        names = shards.names(z, "cloud") + ["effective.pt"]
        if rank > 0:
            names.append("dipole.pt")
        if rank > 1:
            names.append("quadrupole.pt")
        model = base.skeleton(cfg, list(z))
        model.effective = shards.skeleton(z, "effective").effective
        net = shards.assemble(model, {k: fragments[k] for k in names})
        if sum(p.numel() for p in net.parameters()) != sum(book[k]["parameters"] for k in names):
            raise ValueError("Graph-specific column count")
        return net

    return view


def unpack(short, kind):
    if (
        kind not in ("k", "qk")
        or short.shape != (256, 1 if kind == "k" else 2)
        or short.dtype != np.float64
        or not np.isfinite(short).all()
    ):
        raise ValueError("Corrupted static head")
    w = np.zeros((256, 2))
    w[:, -short.shape[1] :] = short
    return w


def load(root, info):
    rank = info["settings"]["permanent_rank"]
    if plan(root, info["elements"], rank, info["group"]) != info:
        raise ValueError("Modified plan")
    fragments = {
        p.name: load_weights(p, "cpu")
        for p, key, _ in inference.checked_files(root, info)
        if key.endswith(".pt")
    }
    model = models(root, info["elements"], rank, fragments)
    arm = info["arm"]
    w = unpack(np.load(root / f"72A/{arm}.npy", allow_pickle=False), arm.split("_")[1])
    with np.load(root / "72A/projection.npz", allow_pickle=False) as f:
        transform = dict(f)
    if (
        transform["center"].shape != (512,)
        or transform["projection"].shape != (512, 128)
        or not all(np.isfinite(x).all() for x in transform.values())
    ):
        raise ValueError("Projection mismatch")
    return model, w, transform, rank


@torch.inference_mode()
def predict(smiles, loaded):
    view, w, t, rank = loaded
    elements = tuple(sorted(set(graph(smiles)["z"])))
    info, g, ties, r, h = inference.evaluate_graph(smiles, view(elements))
    base = inference.describe(smiles, info, ties, r, h)[0]
    table = sites.parameters(base, h, t, w, False)
    table["bonds"] = info["bonds"]
    fields = np.column_stack([table[k] for k in ("q", "core", "grid")])
    if (
        not np.isfinite(fields).all()
        or abs(fields[:, 0].sum() - info["net"]) > 1.0e-10
        or np.any(fields[:, 0] >= fields[:, 1])
        or np.any(fields[:, 2] <= 0)
        or any(np.ptp(fields[ties == z], axis=0).max() > 1e-10 for z in np.unique(ties))
    ):
        raise ValueError("Invalid clouds or symmetry")
    coeff = r["physical"]["coefficients"].numpy()
    if coeff.shape != (len(table["z"]), (0, 2, 5)[rank]) or not np.isfinite(coeff).all():
        raise ValueError("Wrong moment rank")
    if rank:
        axes = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
        table.update(recipe=axes.tolist(), coeff=coeff.tolist())
    return table


def evaluate(smiles, loaded):
    return {s: predict(s, loaded) for s in dict.fromkeys(smiles)}
