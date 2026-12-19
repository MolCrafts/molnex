"""Build the common energy/force map for all physical and aggregate controls."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nonbonded.identity import digest, read, save
from split_readout import features, pilot
from split_readout import kernel as k
from split_readout.kernel import checked

APPROVAL = "e0e03b2c5bcb89a27c845b484c422d4e8f5607533265f2ebe1d151a5a48aed6e"


def authorized(root):
    qa = read(root / "pilot/cal1.json", APPROVAL)
    checked(
        qa["signature"] == pilot.signature()
        and qa["passed"]
        and qa["fit"]["rank"] == 24
        and qa["fit"]["error"] < 1e-7
        and qa["null"]["change"] < 1e-8
        and set(qa["compile"]) == {"design", "encode", "coefficients"}
        and all(v["graphs"] == 1 and v["breaks"] == 0 for v in qa["compile"].values()),
        "Missing current fit and compiler checks",
    )


def generate(root):
    authorized(root)
    d = pilot.load(root)
    path = root / "cache/design.npz"
    checked(not path.exists(), "Cannot overwrite design")
    proj, z = features.descriptors(d)
    compiled = torch.compile(k.design, dynamic=False, fullgraph=True)
    start = perf_counter()
    x = np.concatenate(list(features.blocks(d, z, np.arange(len(d["n"])), fn=compiled)))
    duration = perf_counter() - start
    checked(x.shape == (8256, 4, k.FEATURES) and np.isfinite(x).all(), "Invalid real operator")
    ids = np.arange(0, 8256, 177)
    test = features.compare(d, z, ids, x[ids])
    # Prove each graph has been assigned to exactly one supervised split and
    # demonstrate that no development descriptor affected standardization.
    left = d["slices"][:, 0]
    right = d["slices"][:, 2]
    for val in (left, right):
        np.testing.assert_array_equal(d["site_dev"][val], d["dev"])
    train = ~d["site_dev"]
    ref = k.prepare(d["element"][train], d["h"][train])
    np.testing.assert_array_equal(
        k.arrays(d["element"][train], d["q"][train], d["h"][train], ref), z[train]
    )
    np.savez(path, **proj, site=z, x=x)
    print(duration, test, flush=True)
    print(
        save(
            path.with_suffix(".json"),
            dict(
                approval=APPROVAL,
                signature=pilot.signature(),
                arrays=digest(path),
                seconds=duration,
                parity=test,
                shape=list(x.shape),
                program=digest(Path(__file__)),
            ),
        )
    )


def load(root, pin):
    authorized(root)
    p = root / "cache/design.npz"
    doc = read(p.with_suffix(".json"), pin)
    checked(
        doc["signature"] == pilot.signature()
        and doc["arrays"] == digest(p)
        and doc["approval"] == APPROVAL
        and doc["program"] == digest(Path(__file__))
        and doc["shape"] == [8256, 4, k.FEATURES],
        "Wrong feature operator",
    )
    with np.load(p, allow_pickle=False) as raw:
        return dict(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    generate(**vars(p.parse_args()))
