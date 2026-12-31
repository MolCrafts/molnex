"""Prepare static training geometry and train-only element means for the permanent model."""

from __future__ import annotations

import argparse
import multiprocessing
import os
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from axes import frames
from packed import NATIVE_CACHE, offsets, sha
from reference import ELEMENTS, points
from train import read_json, save_json

PROBES = 32


def density_probes(z, x):
    """Give each scale the same number of samples after its own burial test."""
    return np.concatenate(
        [points(z, x, (scale,), count=16, phase=0.172, samples=PROBES // 2) for scale in (1.4, 1.8)]
    )


def prepare(task):
    source, dest, name, digest = task
    if sha(source / name) != digest:
        raise ValueError(name)
    d = torch.load(source / name, map_location="cpu", weights_only=True)
    n = d["n"]
    offset = offsets(n)
    pair = d["pairs"] + torch.repeat_interleave(offset, d["e"])[:, None]
    local = frames(d["z"].numpy(), pair.numpy(), d["equivalent"].numpy(), d["node"].numpy())
    r = local.recipes
    # Use local indices on disk so that independently packed graphs can share a block.
    axes, mask = map(torch.from_numpy, local.basis(d["x"].double().numpy()))
    r[:, 1:] -= torch.repeat_interleave(offset, n).numpy()[:, None]
    grids = []
    for z, x in zip(d["z"].split(n.tolist()), d["x"].split(n.tolist()), strict=True):
        grids.append(density_probes(z.tolist(), x.numpy()))
    live = torch.repeat_interleave(~d["holdout"], n)
    core = {}
    for element in ELEMENTS:
        sel = live & (d["z"] == element)
        count = int(sel.sum())
        if not count:
            continue
        size = d["shell_count"][sel].unique().item()
        core[element] = [
            size,
            count,
            d["pop"][sel].sum(0).numpy(),
            d["width"][sel].sum(0).numpy(),
        ]
    out = dict(
        axes=axes,
        frame_mask=mask,
        recipe=torch.from_numpy(r),
        probes=torch.from_numpy(np.stack(grids)),
    )
    tmp = dest / (name + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, dest / name)
    return name, sha(dest / name), core, np.bincount(r[:, 0], minlength=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if sha(args.source / "manifest.json") != NATIVE_CACHE:
        raise ValueError("stale parent")
    folder = args.dest
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    manifest = read_json(args.source / "manifest.json")
    if manifest["extension"] != sha(Path(mp._core.__file__)):
        raise ValueError("Wrong MolPy runtime for parent dataset")
    files = manifest["blocks"]
    torch.set_num_threads(1)
    jobs = [(args.source, folder, k, v) for k, v in files.items()]
    elements = {}
    frames = np.zeros(8, dtype=int)
    blocks = {}
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for name, digest, core, hist in pool.imap(prepare, jobs):
            blocks[name] = digest
            frames += hist
            for z, (n, count, pop, width) in core.items():
                agg = elements.setdefault(z, [n, 0, np.zeros(5), np.zeros(5)])
                if agg[0] != n:
                    raise ValueError("shell count changed")
                agg[1] += count
                agg[2] += pop
                agg[3] += width
            if len(blocks) % 10 == 0:
                print(len(blocks), flush=True)
    prior = {
        z: dict(slots=s, count=n, pop=(p / n).tolist(), width=(w / n).tolist())
        for z, (s, n, p, w) in elements.items()
    }
    save_json(
        dict(
            parent=NATIVE_CACHE,
            molpy=mp.__version__,
            extension=manifest["extension"],
            blocks=blocks,
            source={
                f: sha(Path(__file__).with_name(f))
                for f in (
                    "axes.py",
                    "density_cache.py",
                    "reference.py",
                    "surface_directions.json",
                )
            },
            probes=PROBES,
            elements=prior,
            frames=frames.tolist(),
        ),
        folder / "manifest.json",
    )
    print(prior, frames)


if __name__ == "__main__":
    main()
