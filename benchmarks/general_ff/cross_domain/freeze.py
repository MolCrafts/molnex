"""Export the locked checkpoint selection. Read one arm without a training tree."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save

LOCK = "1f16ec732b6a43ef895debe5976e1fecac69a971c82697338bd89b991eedf7c0"
OUT = "3409716a1845aea4558459d117a1961fb05cd536b4eba3df42667c61918645d0"
B8M = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
SELECTION = "8cfc127e8df261532dd95741f7a670c46b22d8cb397667d4a58c7e12b3716219"
REPLAY = "f09b88a2db150c4baca676aee05865471d557c468693585fa18e06649fea3db2"
PROJECTION = "f0503e492865997c683ab02f640fa76c5e620e60ac3ef1fdbf9e9e95358c2d1e"
STEPS = {"static": 6528, "mutual": 4608}


def seal(root):
    from cross_domain.replay import choose, projection

    src = root / "results"
    replay = read(src / "replay.json", REPLAY)
    selected = choose(root, verify=True)
    transform = projection(root)
    if (
        digest(root / "evidence/freeze.md") != LOCK
        or replay["selection"] != SELECTION
        or digest(src / "selected.json") != SELECTION
        or digest(root / "cache/projection.npz") != PROJECTION
        or digest(root / "evidence/approval.json")
        != "45e46263d91cee17d3fda7a0096d0ea7002d84b454c69133db4564eec511b102"
    ):
        raise ValueError("No sealed selection")
    target = root / "release"
    target.mkdir(exist_ok=True)
    shutil.copyfile(root / "cache/projection.npz", target / "projection.npz")
    with np.load(target / "projection.npz", allow_pickle=False) as z:
        for k, v in transform.items():
            np.testing.assert_array_equal(z[k], v)
    files = {}
    for mode, step in STEPS.items():
        if selected[mode]["step"] != step or replay["scores"][mode]["step"] != step:
            raise ValueError("Changed selection step")
        path = target / (mode + ".npy")
        np.save(path, np.array(selected[mode]["weights"], dtype="<f8"), allow_pickle=False)
        files[mode] = dict(step=step, sha256=digest(path))
    return save(
        target / "manifest.json",
        dict(
            protocol=LOCK,
            selection=SELECTION,
            replay=REPLAY,
            base=B8M,
            projection=PROJECTION,
            files=files,
        ),
    )


def require(root, mode):
    if mode not in STEPS:
        raise ValueError("Unknown frozen arm")
    folder = root / "release"
    m = read(folder / "manifest.json", OUT)
    path = folder / (mode + ".npy")
    archive = folder / "projection.npz"
    if (
        m["protocol"] != LOCK
        or m["selection"] != SELECTION
        or m["base"] != B8M
        or digest(path) != m["files"][mode]["sha256"]
        or digest(archive) != PROJECTION
    ):
        raise ValueError("Invalid release")
    weights = np.load(path, allow_pickle=False)
    with np.load(archive, allow_pickle=False) as z:
        t = dict(z)
    if (
        weights.shape != (512, 4)
        or not np.isfinite(weights).all()
        or t["center"].shape != (512,)
        or t["projection"].shape != (512, 128)
        or not all(np.isfinite(v).all() for v in t.values())
    ):
        raise ValueError("Invalid parameter values")
    return weights, t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(seal(a.root))
    for k in STEPS:
        require(a.root, k)
