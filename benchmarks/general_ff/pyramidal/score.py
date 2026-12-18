"""Report all fixed controls on fresh NH2 scaffolds. No refitting."""

from __future__ import annotations

import argparse
from pathlib import Path

from field_response import common as c
from pyramidal import fit, metrics, observations, readout

TRAIN = "bf79264d843ec035c2bae9d17ef746123ecd59420838c2a58c7cfac68a4fe7fb"
LOCK = "6ba725bf322b07c1358c2cd60a4298aaa8118c9a94da2067d231df8dd9107361"


def sealed(root):
    data = c.read(root / "records/lock.json", LOCK)
    c.require(
        all(data[k] == v for k, v in fit.signature().items())
        and data["train"] == TRAIN
        and not data["held_scored"]
        and not data["production"]
        and data["chosen"] in readout.METHODS,
        "Mismatched study",
    )
    return data


def run(a):
    info = sealed(a.root)
    selected = info["chosen"]
    data = readout.load(a.root, a.path, a.sha, "held")
    prior = {r["group"] for r in observations.lookup(a.root, "train")}
    c.require(not prior.intersection(r["group"] for r in data.rows), "Train / holdout leakage")
    results = metrics.by_family(data, info["weights"], selected)
    for k, d in results.items():
        row = d["all"]
        print(k, row["n"], row["signal"], row["harm"], row["transfer"])
        print(row["mean"][0], row["mean"][metrics.METHODS.index(selected)])
    proof = dict(
        lock=LOCK,
        source=a.sha,
        program=c.digest(__file__),
        selected=selected,
        graphs=len(data.rows),
        sites=len(data.t),
        production=False,
        results=results,
    )
    print(c.save(a.root / "records/results.json", proof))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("sha")
    run(p.parse_args())
