"""Select a sealed readout and load only the required static graph shards."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from chemistry import mapped_mol
from cross_domain import context
from cross_domain.freeze import B8M, LOCK, PROJECTION
from generalization import channels
from medium.shards import names
from native_release.pins import SEALED
from native_tables import inference
from nonbonded.descriptors import LIMITS
from nonbonded.identity import digest, read
from nonbonded.pair_export import MASS, common_row

MODES = ("static", "mutual")
SUITES = ("26A", "27A", "30A")
FIXED_RANK = {"60A": 2, "65A": 2}
PROTOCOLS = {
    "65A": "5fbc30e5f70dc04c830f9b24fa08ab02148e7616ff634609367e2b75ab61bf0e",
    "60A": "e7dbf6b934a25cb3d5db9de47ad16a2f914923856aa8f7361f5a569950c81fd5",
    "27A": "2de82a98a8fba8824034e605e7af6532defe206d0da9d709478d61e4035696bd",
    "30A": "646ba283e090320c50f1f3b0f12405c8bd17b0aed68d5ed2c97cf92f81d547ee",
}


def identify(meta, version, mode):
    if meta["projection"] != PROJECTION or mode not in MODES:
        raise ValueError("Invalid projection or mode")
    if version == "26A":
        if meta["base"] != B8M or meta["protocol"] != LOCK:
            raise ValueError("Different graph origin")
        return mode, meta["files"][mode], LOCK, context.WIDTH
    origin = {"base": B8M, "channels": digest(Path(channels.__file__))}
    if version in ("30A", "60A"):
        origin.update(initial=SEALED["27A"])
    if version == "65A":
        origin.update(initial=SEALED["60A"])
    if version in FIXED_RANK:
        origin.update(permanent_rank=FIXED_RANK[version])
    if (
        meta["schema"] != "molnex.static-readout.v1"
        or meta["task"] != version
        or meta["protocol"] != PROTOCOLS[version]
        or meta["origin"] != origin
    ):
        raise ValueError("Unrecognized training source")
    arm = meta["choice"][mode]
    choices = (
        ("coarse25", "coarse50", "fine25", "fine50")
        if version == "27A"
        else ("quarter", "unit", "four")
    )
    if version == "65A":
        choices = ("low", "half", "high")
    if arm not in [prefix + "_" + mode for prefix in choices]:
        raise ValueError("Different release arm")
    data = meta["tables"][arm]
    width, cols = data["shape"]
    if (
        width not in (context.WIDTH, channels.WIDTH)
        or cols != 4
        or (version in FIXED_RANK and width != channels.WIDTH)
        or (version == "27A" and (width == 512) != arm.startswith("coarse"))
    ):
        raise ValueError("Wrong layout")
    return arm, data, meta["freeze"], width


def matched(root, version, mode, rank):
    """Return only the readout assets. The caller plans graph components separately."""
    if (
        type(rank) is not int
        or rank not in (0, 1, 2)
        or not SEALED.get(version)
        or mode not in MODES
        or version not in (*SUITES, *FIXED_RANK)
        or FIXED_RANK.get(version, rank) != rank
        or (version == "26A" and rank != 0)
    ):
        raise ValueError("Incompatible short-range release, mode or permanent rank")
    stamp = SEALED[version]
    meta = read(root / version / "manifest.json", stamp)
    key, arm, freeze, width = identify(meta, version, mode)
    return dict(
        arm=key,
        width=width,
        freeze=freeze,
        signed=stamp,
        step=arm["step"],
        files={
            f"{version}/manifest.json": stamp,
            f"{version}/{key}.npy": arm["sha256"],
            f"{version}/projection.npz": PROJECTION,
        },
    )


def plan(root, version, mode, elements):
    if (
        version not in SUITES
        or not SEALED.get(version)
        or mode not in MODES
        or not elements
        or not set(elements) <= set(MASS)
    ):
        raise ValueError("Unsupported or not yet sealed release, mode or element set")
    selected = sorted(set(elements))
    book = read(root / "b8m/manifest.json", B8M)
    extra = matched(root, version, mode, 0)
    width = extra["width"]
    files = {**extra["files"], "b8m/manifest.json": B8M}
    paths = names(selected, "cloud") + ["effective.pt"]
    table = book["files"]
    files.update({"b8m/" + p: table[p]["sha256"] for p in paths})
    return dict(
        model="B8-M R1",
        version=version,
        mode=mode,
        arm=extra["arm"],
        width=width,
        categories=8 if width == 512 else 16,
        step=extra["step"],
        permanent_rank=0,
        polarization=mode == "mutual",
        source=book["source"],
        elements=selected,
        files=files,
        full_r1_parameters=book["parameters"],
        retained_r1_parameters=sum(table[p]["parameters"] for p in paths),
        retained_r1_tensor_files_bytes=sum(table[p]["bytes"] for p in paths),
        freeze=extra["freeze"],
        signed=extra["signed"],
    )


def load(root, info):
    if plan(root, info["version"], info["mode"], info["elements"]) != info:
        raise ValueError("Changed request")
    graph = inference.assemble_plan(root, info)
    w, transform = readout(root, info)
    return graph, w, transform


def readout(root, info):
    """Load the validated short-range arrays after verifying the selected paths."""
    folder = root / info["version"]
    w = np.load(folder / (info["arm"] + ".npy"), allow_pickle=False)
    with np.load(folder / "projection.npz", allow_pickle=False) as data:
        transform = dict(data)
    if (
        w.shape != (info["width"], 4)
        or w.dtype != np.float64
        or not np.isfinite(w).all()
        or transform["center"].shape != (512,)
        or transform["projection"].shape != (512, 128)
        or any(not np.isfinite(a).all() for a in transform.values())
    ):
        raise ValueError("Malformed released arrays")
    return w, transform


def classify(state, width):
    if width == context.WIDTH:
        return state[1]
    if width != channels.WIDTH:
        raise ValueError("Unknown feature width")
    return channels.classify(mapped_mol(state[0]["smiles"]))


def materialize(state, partner, mode, w, transform, *, dinitrogen=False):
    if mode not in MODES or w.shape not in ((512, 4), (1024, 4)) or not np.isfinite(w).all():
        raise ValueError("Wrong short-range weights")
    if w.shape[0] == context.WIDTH:
        return inference.materialize(state, partner, mode, w, transform)
    # Retain just the coarse and fine blocks that can meet in this system.
    labels = classify(state, len(w))
    use = np.unique(partner)
    if (
        not np.issubdtype(use.dtype, np.integer)
        or not len(use)
        or use.min() < 0
        or use.max() >= channels.NC
    ):
        raise ValueError("Bad partner category")
    t, original, even, _ = state
    if not np.array_equal(channels.PARENT[labels], original):
        raise ValueError("Incompatible labels")
    features, prior = context.basis(t, even, transform)
    base = features[:, channels.PARENT[use]] @ w[: context.WIDTH]
    # The 512 additional coefficients are 16 sparse 32-column blocks.
    one = np.eye(channels.NC)[labels]
    direct = 0.5 * np.concatenate((one, one * np.asarray(t["q"])[:, None]), axis=1)
    extra = np.einsum("ij,kjl->ikl", direct, w[context.WIDTH :].reshape(16, 32, 4)[use])
    fields = prior[:, None, :] * np.exp(np.tanh(base + extra) * np.asarray(LIMITS))
    if not np.isfinite(fields).all() or np.min(fields) <= 0:
        raise ValueError("Invalid site table")
    row = common_row(t, mode == "mutual", dinitrogen=dinitrogen)
    row.update(category=labels.tolist(), blocks=use.tolist(), abcd=fields.tolist())
    return row
