"""Shard the physical model. A point request never reads multipoles or deformation arrays."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from compact_prior import archive
from compact_response import encoder, fit, readout, subset
from field_response.common import require
from reference import ELEMENTS

SCHEMA = "general-ff.weights.133.1"
NODE = "core.encoder.node.weight"
SPLIT = ("sites.2.weight", "sites.2.bias", "scales")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def package(dest, student, fitted):
    net = encoder.Physical(encoder.prior(student), "shared", ELEMENTS, 2)
    params = readout.restore(fitted)
    dest.mkdir()
    groups = {"core": {}, "context": {}, "sites": {}}
    for k, v in net.state_dict().items():
        a = v.numpy()
        if k == NODE:
            for idx, z in enumerate(net.elements):
                groups[f"z{z}"] = {NODE: a[:, idx : idx + 1]}
            groups["core"][NODE] = a[:, len(net.elements) :]
        elif k in SPLIT:
            groups.setdefault("dipole", {})[k] = a[:2]
            groups.setdefault("quadrupole", {})[k] = a[2:]
        else:
            partition = {"core": "core", "layers": "context", "sites": "sites"}
            groups[partition[k.split(".")[0]]][k] = a
    for v, w in params.items():
        groups[v + "_shape"] = {k: t for k, t in w.items() if k not in fit.ARMS}
        for k in fit.ARMS:
            groups[v + "_" + k] = {k: w[k]}
    files = {}
    for name, table in sorted(groups.items()):
        p = dest / (name + ".npz")
        np.savez(p, **dict(sorted(table.items())))
        files[p.name] = dict(hash=sha(p), slots=sum(t.size for t in table.values()))
    meta = dict(schema=SCHEMA, source=encoder.ARCHIVE, fit=readout.FITTED, shards=files)
    (dest / "index.json").write_text(json.dumps(meta, sort_keys=True, separators=(",", ":")) + "\n")
    return sha(dest / "index.json")


def names(elements, rank, variant, mode):
    physical = sorted(set(elements))
    require(
        type(rank) is int
        and rank in (0, 1, 2)
        and variant in encoder.VARIANTS
        and mode in (*fit.ARMS, subset.OFF)
        and (rank or mode == subset.OFF)
        and physical
        and set(physical) <= set(ELEMENTS),
        "Incompatible switches",
    )
    groups = ["core", *[f"z{z}" for z in physical]]
    if rank:
        groups += ["sites", "dipole"]
    if rank == 2:
        groups += ["quadrupole"]
    if mode != subset.OFF:
        if variant == "shared":
            groups += ["context"]
        groups += [variant + "_shape", variant + "_" + mode]
    return [k + ".npz" for k in groups]


def plan(path, stamp, elements, rank, variant, mode):
    require(sha(path / "index.json") == stamp, "Wrong weight index")
    info = json.loads((path / "index.json").read_bytes())
    require(
        info["schema"] == SCHEMA
        and info["source"] == encoder.ARCHIVE
        and info["fit"] == readout.FITTED,
        "Incompatible weights",
    )
    selected = names(elements, rank, variant, mode)
    files = {k: info["shards"][k] for k in selected}
    buffers = encoder.RANK[rank]
    return dict(
        files=files,
        elements=sorted(set(elements)),
        rank=rank,
        variant=variant,
        mode=mode,
        combined=sum(f["slots"] for f in files.values()) - buffers,
        buffers=buffers,
    )


def load(path, stamp, elements, rank, variant, mode):
    entry = plan(path, stamp, elements, rank, variant, mode)
    weights = {}
    projection = {}
    for name, details in entry["files"].items():
        p = Path(path) / name
        require(sha(p) == details["hash"], "Altered weight shard " + name)
        with np.load(p, allow_pickle=False) as f:
            for k in f:
                value = f[k]
                require(value.dtype == np.float64 and np.isfinite(value).all(), "Bad array " + k)
                if name.startswith(("shared_", "physical_")):
                    require(k not in projection, "Repeated coefficient")
                    projection[k] = value
                else:
                    weights.setdefault(k, []).append(torch.from_numpy(value))
    net = encoder.Physical(
        archive.skeleton("prior"), variant, elements, rank, motion=mode != subset.OFF
    )
    state = {}
    for k, v in weights.items():
        if k == NODE:
            # The shared descriptor columns are at the end of the input.
            state[k] = torch.cat([*v[1:], v[0]], dim=1)
        elif k in SPLIT:
            state[k] = torch.cat(v, dim=0)
        else:
            require(len(v) == 1, "Duplicate tensor " + k)
            state[k] = v[0]
    require(
        {k: v.shape for k, v in projection.items()} == subset.shapes(variant, mode),
        "Bad response arrays",
    )
    net.load_state_dict(state, strict=True, assign=True)
    net.eval().requires_grad_(False)
    sizes = subset.state_count(net, projection)
    require(all(sizes[k] == entry[k] for k in ("combined", "buffers")), "Incorrect capacity")
    return net, projection
