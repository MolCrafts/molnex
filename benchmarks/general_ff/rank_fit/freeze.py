"""Seal only the selected rank-two readouts and their matched energy controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cross_domain.freeze import B8M, PROJECTION
from fixed_fit import publish
from fixed_fit.contract import digest, read, require
from generalization import channels, freeze
from rank_fit import data, preflight, replay
from rigid_force import kernel
from rigid_force import replay as radial_replay


def origin():
    return dict(
        base=B8M, channels=digest(Path(channels.__file__)), initial=freeze.OUT, permanent_rank=2
    )


def seal(root, base, previous, manual, stamp):
    gate = preflight.cpu(root, preflight.audit(root, previous))
    require(read(root / "evidence/readiness.json") == gate, "Stale physics or training gate")
    records, sources = radial_replay.choose(root, base)
    choice = radial_replay.winners(records)
    checked = read(root / "results/replay.json", stamp)
    require(
        checked["base"] == freeze.OUT
        and checked["initial"] == gate["initial"]
        and checked["native"] == gate["native"]
        and sources == checked["sources"]
        and sources["data"] == gate["inputs"]
        and set(checked["scores"]) == set(kernel.ARMS),
        "Different selected arms",
    )
    matrices = {}
    for k in choice.values():
        w = records[k]["weights"]
        require(w.shape == (1024, 4) and np.isfinite(w).all(), "Invalid deployed array")
        matrices[k] = w
    key = publish.publish(
        root,
        name=data.SCHEMA,
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=data.PROTOCOL,
        choice=choice,
        origin=origin(),
        matrices=matrices,
        projection=(base / "release/projection.npz", PROJECTION),
    )
    for m, k in choice.items():
        w, _ = recover(root, m, key)
        np.testing.assert_array_equal(w, matrices[k])
    return key


def recover(root, mode, expected):
    manifest = publish.header(root, expected, data.SCHEMA)
    require(
        manifest["origin"] == origin()
        and manifest["protocol"] == data.PROTOCOL
        and mode in (*kernel.MODES, *kernel.ARMS[:2]),
        "Unrecognized training context",
    )
    arm = manifest["choice"][mode]
    if mode in kernel.MODES:
        require(arm in kernel.ARMS[2:] and arm.endswith("_" + mode), "Invalid winner")
    else:
        require(arm == mode, "Control changed")
    return publish.weights(root, manifest, arm, {(1024, 4)}), publish.projection(
        root, manifest, PROJECTION
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "previous"):
        p.add_argument(k, type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    print(seal(**vars(p.parse_args())))
