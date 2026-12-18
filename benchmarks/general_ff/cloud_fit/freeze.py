"""Read only the selected 31B charge and exponent residual, without the training cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from cloud_fit import kernel, sites
from cloud_fit.joining import PROTOCOL
from cross_domain.freeze import B8M, PROJECTION
from fixed_fit import publish
from fixed_fit.contract import digest
from fixed_fit.contract import require as ensure

OUT = "87e33467b0e84acca5abb932661ad5bf163f8ea2093eb233acc70a265d0cd254"


def seal(root, work, manual, stamp):
    from cloud_fit import replay

    records, _ = replay.profiles(work)
    audited = publish.verify(work, stamp, PROTOCOL)
    choice = min(records, key=lambda k: audited["scores"][k]["score"])
    ensure(audited["lookup"] == digest(Path(sites.__file__)), "Different readout")
    return publish.publish(
        work,
        name="31B",
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=PROTOCOL,
        choice=choice,
        origin=dict(base=B8M, sites=digest(Path(sites.__file__))),
        matrices={choice: records[choice]["weights"]},
        projection=(root / "cache/projection.npz", PROJECTION),
    )


def require(work, expected=None):
    record = publish.header(work, OUT if expected is None else expected, "31B")
    ensure(
        record["origin"] == dict(base=B8M, sites=digest(Path(sites.__file__)))
        and record["protocol"] == PROTOCOL,
        "Wrong 31B contents",
    )
    arm = record["choice"]
    ensure(arm in ("physical", "effective", *kernel.ARMS), "Unknown cloud profile")
    w = publish.weights(work, record, arm, {(256, 2)})
    return w, publish.projection(work, record, PROJECTION), arm.startswith("effective")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    a = p.parse_args()
    key = seal(**vars(a))
    print(key)
    require(a.work, key)
