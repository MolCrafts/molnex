"""Release only the two selected 27A branches as independent optional parameter tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from cross_domain.freeze import B8M, PROJECTION
from fixed_fit import publish
from fixed_fit.contract import digest
from fixed_fit.contract import require as ensure
from generalization import channels, replay
from generalization.stage import PROTOCOL

OUT = "9cbe41566d53aee58d8fa43dae0f4d5a113ab57b55a62887dd120f3b42d31fec"


def seal(root, manual, stamp):
    records, _ = replay.choose(root)
    choice = replay.winners(records)
    return publish.publish(
        root,
        name="27A",
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=PROTOCOL,
        choice=choice,
        origin=dict(base=B8M, channels=digest(Path(channels.__file__))),
        matrices={k: records[k]["weights"] for k in choice.values()},
        projection=(root / "cache/projection.npz", PROJECTION),
    )


def require(root, mode, expected=None):
    record = publish.header(root, OUT if expected is None else expected, "27A")
    ensure(
        record["origin"] == dict(base=B8M, channels=digest(Path(channels.__file__)))
        and record["protocol"] == PROTOCOL
        and mode in replay.MODES,
        "Wrong 27A mode or source",
    )
    arm = record["choice"][mode]
    ensure(arm in replay.ARMS and arm.endswith("_" + mode), "Invalid arm")
    size = 512 if arm.startswith("coarse") else 1024
    return publish.weights(root, record, arm, {(size, 4)}), publish.projection(
        root, record, PROJECTION
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    a = p.parse_args()
    key = seal(**vars(a))
    print(key)
    for k in replay.MODES:
        require(a.root, k, key)
