"""Seal the two force candidates and the two same-budget energy controls."""

from __future__ import annotations

import argparse
from pathlib import Path

from cross_domain.freeze import B8M, PROJECTION
from fixed_fit import publish
from fixed_fit.contract import digest, read
from fixed_fit.contract import require as ensure
from generalization import channels, freeze
from rigid_force import kernel, replay
from rigid_force.joining import PROTOCOL

OUT = "9cfdca52f5e1503d9026b480fda57afd8df040039b48b6e63f87eb24572b85d9"


def seal(root, base, manual, stamp):
    records, _ = replay.choose(root, base)
    choice = replay.winners(records)
    checked = read(root / "results/replay.json", stamp)
    ensure(
        checked["base"] == freeze.OUT
        and checked["initial"] == digest(root / "evidence/initial.json"),
        "Changed initialization",
    )
    return publish.publish(
        root,
        name="30A",
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=PROTOCOL,
        choice=choice,
        origin=dict(base=B8M, channels=digest(Path(channels.__file__)), initial=freeze.OUT),
        matrices={k: records[k]["weights"] for k in choice.values()},
        projection=(base / "release/projection.npz", PROJECTION),
    )


def require(root, mode, expected=None):
    record = publish.header(root, OUT if expected is None else expected, "30A")
    ensure(
        record["origin"]
        == dict(base=B8M, channels=digest(Path(channels.__file__)), initial=freeze.OUT)
        and record["protocol"] == PROTOCOL
        and mode in (*kernel.MODES, *kernel.ARMS[:2]),
        "Wrong 30A mode or source",
    )
    arm = record["choice"][mode]
    if mode in kernel.MODES:
        ensure(arm in kernel.ARMS[2:] and arm.endswith("_" + mode), "Invalid force choice")
    else:
        ensure(arm == mode, "Invalid energy control")
    return publish.weights(root, record, arm, {(512, 4), (1024, 4)}), publish.projection(
        root, record, PROJECTION
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    a = p.parse_args()
    key = seal(**vars(a))
    print(key)
    for k in (*kernel.MODES, *kernel.ARMS[:2]):
        require(a.root, k, key)
