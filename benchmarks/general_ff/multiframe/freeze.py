"""Publish the two merged linear maps for a fixed B8-M effective-charge profile."""

from __future__ import annotations

import argparse
from pathlib import Path

from fixed_fit import publish
from fixed_fit.contract import require as ensure
from medium.shards import load
from multiframe import kernel, latent
from multiframe.joining import PROTOCOL
from reference import ELEMENTS

OUT = "96cd3a302167a97a3179ced8ef41e2afe82036d6323783596fac5cd3ea39a03e"


def seal(work, b8m, r1, manual, stamp):
    from multiframe import replay

    winner, records, _ = replay.trained(work)
    base = winner.split("_", 1)[0]
    parent = {"b8m": b8m, "r1": r1}[base]
    model, _ = load(parent / "shards/b8m", ELEMENTS, "effective", expected_hash=latent.MODELS[base])
    weights = replay.merge(latent.weights(model), records[winner]["weights"])
    replay.apply(model, weights)
    return publish.publish(
        work,
        name="24A",
        program=Path(replay.__file__),
        manual=manual,
        replay=stamp,
        protocol=PROTOCOL,
        choice=winner,
        origin=dict(base=base, manifest=latent.MODELS[base]),
        matrices={winner: weights},
    )


def require(work, expected=None):
    record = publish.header(work, OUT if expected is None else expected, "24A")
    base = record["origin"]["base"]
    arm = record["choice"]
    ensure(
        record["protocol"] == PROTOCOL
        and base in latent.MODELS
        and record["origin"]["manifest"] == latent.MODELS[base]
        and arm in kernel.ARMS
        and arm.startswith(base + "_"),
        "Changed effective-charge base or selection",
    )
    return base, publish.weights(work, record, arm, {(768,)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "b8m", "r1"):
        p.add_argument(k, type=Path)
    p.add_argument("manual")
    p.add_argument("stamp")
    a = p.parse_args()
    key = seal(**vars(a))
    print(key)
    require(a.work, key)
