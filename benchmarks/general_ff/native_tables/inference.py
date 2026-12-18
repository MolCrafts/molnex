"""Read just the R1 shards needed by the 26A static or mutual table.

Offline graph features and density compression are evaluated once per input
graph. No coordinates, training data or MD code are used here. A sliced
directory contains the original manifests, so the same checks apply to it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
from spherical import GRID

import chemistry
from chemistry import features, mapped_mol
from cross_domain.context import basis, symmetrize
from cross_domain.freeze import B8M, OUT, require
from mbis import valence_shell
from medium.shards import assemble, names, skeleton
from nonbonded.descriptors import LIMITS
from nonbonded.identity import digest, parse, read
from nonbonded.pair_export import MASS, common_row
from predict import graph
from train import load_weights


def inspect(root, elements, mode):
    if mode not in ("static", "mutual") or not elements or not set(elements) <= set(MASS):
        raise ValueError("No such short-range table")
    paths = names(elements, "cloud") + ["effective.pt"]
    root = Path(root)
    book = read(root / "b8m/manifest.json", B8M)
    extra = read(root / "release/manifest.json", OUT)
    frozen = extra["files"][mode]
    files = {
        "b8m/manifest.json": B8M,
        "release/manifest.json": OUT,
        "release/projection.npz": extra["projection"],
        f"release/{mode}.npy": frozen["sha256"],
    }
    tables = book["files"]
    files.update({"b8m/" + p: tables[p]["sha256"] for p in paths})
    return dict(
        model="B8-M R1",
        source=book["source"],
        mode=mode,
        step=frozen["step"],
        permanent_rank=0,
        elements=sorted(set(elements)),
        files=files,
        full_r1_parameters=book["parameters"],
        full_r1_tensor_files_bytes=book["all_bytes"],
        retained_r1_parameters=sum(tables[p]["parameters"] for p in paths),
        retained_r1_tensor_files_bytes=sum(tables[p]["bytes"] for p in paths),
    )


def checked_files(root, plan):
    for name, sha in plan["files"].items():
        p = Path(root) / name
        if p.is_symlink() or digest(p) != sha:
            raise ValueError("Invalid selected file " + name)
        yield p, name, sha


def copy_selection(root, dest, plan):
    dest.mkdir()
    for p, name, sha in checked_files(root, plan):
        f = dest / name
        f.parent.mkdir(exist_ok=True)
        shutil.copyfile(p, f)
        if digest(f) != sha:
            raise OSError("Incomplete shard copy")


def load(root, elements, mode):
    plan = inspect(root, elements, mode)
    weights, projection = require(root, mode)
    return assemble_plan(root, plan), weights, projection, plan


def assemble_plan(root, plan):
    """Read only the graph shards selected by a verified release manifest."""
    selected = plan["elements"]
    net = skeleton(selected, "cloud")
    net.effective = skeleton(selected, "effective").effective
    net.profile = "rank0"
    chunks = {}
    for path, name, _ in checked_files(root, plan):
        if name.endswith(".pt"):
            chunks[path.name] = load_weights(path, "cpu")
    model = assemble(net, chunks)
    if sum(a.numel() for a in model.parameters()) != plan["retained_r1_parameters"]:
        raise ValueError("Unexpected parameters in sliced graph")
    return model


@torch.inference_mode()
def evaluate_graph(smiles, model):
    info = parse(smiles)
    m = mapped_mol(smiles)
    z = info["z"]
    if m.atomic_numbers().tolist() != z or any(m.atoms["isotope"]):
        raise ValueError("Invalid atom map or isotope")
    f = features(m)
    g = graph(z, f)
    if g["pairs"].tolist() != info["bonds"]:
        raise ValueError("Bond map mismatch")
    observed = []
    hook = model.backbone.register_forward_hook(
        lambda _m, _p, x: observed.append(x.detach().cpu().numpy().copy())
    )
    try:
        result = model(g, reference=True)
    finally:
        hook.remove()
    if len(observed) != 1:
        raise ValueError("Expected one backbone call")
    ties = f["equivalent"]
    values = [result["physical"]["charge"]]
    if "effective" in result:
        values.append(result["effective"])
    for raw in values:
        v = raw.numpy()
        if (
            v.shape != (len(z),)
            or not np.isfinite(v).all()
            or abs(v.sum() - chemistry.net_charge(m)) > 1e-10
        ):
            raise ValueError("Bad total charge")
        if any(np.ptp(v[ties == s]) > 1e-10 for s in np.unique(ties)):
            raise ValueError("Inconsistent charges within an equivalence class")
    return info, g, ties, result, observed[0]


def density(z, physical):
    _, core, outer = valence_shell(
        z,
        physical["charge"].numpy(),
        physical["shell_population"].numpy(),
        physical["shell_inverse_width"].numpy(),
        step=GRID,
    )
    return core, outer.inverse_widths[:, 0]


def describe(smiles, info, ties, result, hidden):
    physical = result["physical"]
    q = physical["charge"].numpy()
    eff = result["effective"].numpy()
    z = info["z"]
    core, grid = density(z, physical)
    table = dict(
        smiles=smiles,
        z=z,
        net=info["net"],
        q=q.tolist(),
        effective=eff.tolist(),
        core=core.tolist(),
        grid=grid.tolist(),
    )
    classes, context = symmetrize(table, hidden)
    return table, classes, context, ties


def observe(smiles, model):
    info, _, ties, result, hidden = evaluate_graph(smiles, model)
    if result["physical"]["coefficients"].shape != (len(info["z"]), 0):
        raise ValueError("Unexpected higher multipoles")
    return describe(smiles, info, ties, result, hidden)


def materialize(record, partner, mode, weights, projection):
    t, c, even, _ = record
    use = np.unique(partner)
    features, prior = basis(t, even, projection)
    if (
        mode not in ("static", "mutual")
        or not len(use)
        or use.min() < 0
        or use.max() >= features.shape[1]
    ):
        raise ValueError("Unknown counterpart category or table")
    fields = prior[:, None, :] * np.exp(np.tanh(features[:, use] @ weights) * np.asarray(LIMITS))
    if not np.isfinite(fields).all() or np.min(fields) <= 0:
        raise ValueError("Bad site parameters")
    out = common_row(t, mode == "mutual")
    out.update(category=c.tolist(), blocks=use.tolist(), abcd=fields.tolist())
    return out
