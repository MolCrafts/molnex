"""Frozen static charge and radial exponent readout with explicit element slicing."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from spherical import GRID

from chemistry import mapped_mol
from cloud_fit import sites
from cross_domain.freeze import PROJECTION
from medium import shards
from native_rank import selection
from native_tables import inference
from nonbonded.identity import digest, parse, read
from nonbonded.pair_export import MASS
from train import load_weights

SPEC = "668210c2584a1ef4ca8166c59e05e7e1ba72bcdba475300bb78d2c778fbcd764"
SIGNED = "87e33467b0e84acca5abb932661ad5bf163f8ea2093eb233acc70a265d0cd254"
REPLAY = "c1185739258c9d06f5e05b2cc1532eca133d077e3d837aa4eb93160f39bb6e80"
ARM = "effective_qk"
SETTINGS = dict(permanent_rank=0, penetration=True, polarization=False, short_range="off")


def graph(smiles):
    if not isinstance(smiles, str) or not smiles or re.search(r"\s", smiles):
        raise ValueError("Use an explicit mapped molecule")
    mol = mapped_mol(smiles)
    info = parse(smiles)
    if (
        len(info["z"]) < 2
        or not set(info["z"]) <= set(MASS)
        or mol.topology().n_components != 1
        or any(a.get("isotope", 0) for a in mol.atoms)
    ):
        raise ValueError("Use one connected supported molecule of at least two nonisotopic atoms")
    return info


def plan(root, elements):
    if not elements or list(elements) != sorted(set(elements)) or not set(elements) <= set(MASS):
        raise ValueError("Unsupported elements")
    book = read(root / "b8m/manifest.json", selection.R1)
    seal = read(root / "31B/manifest.json", SIGNED)
    meta = seal["tables"][ARM]
    if (
        seal["task"] != "31B"
        or seal["replay"] != REPLAY
        or seal["choice"] != ARM
        or seal["origin"] != {"base": selection.R1, "sites": digest(Path(sites.__file__))}
        or seal["projection"] != PROJECTION
        or meta["shape"] != [256, 2]
    ):
        raise ValueError("Wrong readout release")
    paths = shards.names(elements, "cloud") + ["effective.pt"]
    files = {
        "31B/manifest.json": SIGNED,
        "31B/projection.npz": PROJECTION,
        f"31B/{ARM}.npy": meta["sha256"],
        "b8m/manifest.json": selection.R1,
    }
    selected = book["files"]
    files.update({"b8m/" + k: selected[k]["sha256"] for k in paths})
    return dict(
        spec=selection.SPEC,
        cloud_spec=SPEC,
        base=selection.R1,
        model="B8-M R1",
        version="31B",
        arm=ARM,
        mode="static",
        short_range=None,
        settings=SETTINGS,
        signed=SIGNED,
        elements=list(elements),
        files=files,
        full_r1_parameters=book["parameters"],
        retained_r1_parameters=sum(selected[k]["parameters"] for k in paths),
        retained_r1_tensor_files_bytes=sum(selected[k]["bytes"] for k in paths),
        extra_readout_parameters=512,
        graph_specific_columns=True,
    )


def load(root, info):
    if plan(root, info["elements"]) != info:
        raise ValueError("Altered element or switch selection")
    # Keep the system union on disk. Within a request, assemble the same
    # graph-specific matrix even if a spectator molecule adds a new element.
    # Strict assignment shares unchanged tensors. Bound the two recent views.
    fragments = {
        p.name: load_weights(p, "cpu")
        for p, name, _ in inference.checked_files(root, info)
        if name.endswith(".pt")
    }
    book = read(root / "b8m/manifest.json", selection.R1)["files"]

    @lru_cache(maxsize=2)
    def model(elements):
        if not elements or not set(elements) <= set(info["elements"]):
            raise ValueError("Graph outside the selected union")
        active = list(elements)
        names = shards.names(active, "cloud") + ["effective.pt"]
        net = shards.skeleton(active, "cloud")
        net.effective = shards.skeleton(active, "effective").effective
        net.profile = "rank0"
        net = shards.assemble(net, {p: fragments[p] for p in names})
        expected = sum(book[p]["parameters"] for p in names)
        if sum(p.numel() for p in net.parameters()) != expected:
            raise ValueError("Wrong graph-specific subnetwork")
        return net

    w = np.load(root / f"31B/{ARM}.npy", allow_pickle=False)
    with np.load(root / "31B/projection.npz", allow_pickle=False) as data:
        transform = dict(data)
    if (
        w.shape != (256, 2)
        or w.dtype != np.float64
        or not np.isfinite(w).all()
        or transform["center"].shape != (512,)
        or transform["projection"].shape != (512, 128)
        or not all(np.isfinite(v).all() for v in transform.values())
    ):
        raise ValueError("Corrupt static readout")
    return model, w, transform


@torch.inference_mode()
def predict(smiles, loaded):
    view, w, transform = loaded
    model = view(tuple(sorted(set(graph(smiles)["z"]))))
    info, _, ties, result, hidden = inference.evaluate_graph(smiles, model)
    if result["physical"]["coefficients"].shape != (len(info["z"]), 0):
        raise ValueError("Higher moments were not requested")
    base, *_ = inference.describe(smiles, info, ties, result, hidden)
    corrected = sites.parameters(base, hidden, transform, w, True)
    q, core, k = [np.asarray(corrected[t], float) for t in ("q", "core", "grid")]
    fields = np.column_stack((q, core, k))
    if (
        not np.isfinite(fields).all()
        or abs(q.sum() - info["net"]) > 1e-10
        or not np.all(core > 0)
        or not np.all(core - q > 0)
        or not np.all(k > 0)
        or np.any(np.rint(k / GRID) * GRID != k)
        or any(np.ptp(fields[ties == t], axis=0).max() > 1e-10 for t in np.unique(ties))
    ):
        raise ValueError("Invalid cloud conservation, symmetry, population or grid")
    return dict(corrected, bonds=info["bonds"]), base


def evaluate(smiles, loaded):
    return {s: predict(s, loaded)[0] for s in dict.fromkeys(smiles)}
