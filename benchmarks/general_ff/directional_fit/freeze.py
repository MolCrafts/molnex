"""Lock both the directional winner and its element-only control before confirmation."""

from __future__ import annotations

import argparse
from pathlib import Path

from directional_fit import native, replay
from fixed_fit import publish
from fixed_fit.contract import digest, read, require


def seal(root, manual, stamp):
    rows, sources = replay.candidates(root)
    record = read(root / "results/replay.json", stamp)
    choice, passed = replay.decide({k: v["metrics"] for k, v in rows.items()}, record["reference"])
    require(record["passed"] == passed and record["sources"] == sources, "Approval changed")
    return publish.publish(
        root,
        name="55A",
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=native.PROTOCOL,
        choice=choice,
        origin=dict(base=native.BASE, readout=digest(Path(native.__file__)), eligible=passed),
        matrices={k: rows[k]["weights"] for k in set(choice.values())},
    )


def readout(root, stamp):
    obj = publish.header(root, stamp, "55A")
    origin = obj["origin"]
    require(
        origin["base"] == native.BASE
        and origin["readout"] == digest(Path(native.__file__))
        and obj["protocol"] == native.PROTOCOL
        and set(obj["choice"]) == {"best", "element"}
        and obj["choice"]["best"] in native.NAMES
        and obj["choice"]["element"] in native.NAMES[:4],
        "Incorrect subnetwork",
    )
    return obj, {k: publish.weights(root, obj, k, {(2, 8)}) for k in set(obj["choice"].values())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    a = p.parse_args()
    key = seal(**vars(a))
    record, _ = readout(a.root, key)
    print(record["choice"], record["origin"]["eligible"], key)
