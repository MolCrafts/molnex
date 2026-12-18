"""Identify training-side PubChem graphs, with the same historical boundary as study 32."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import molpy as mp

import scaffold_registry as registry
import scaffold_spice as spice
from conformers.pack import SOURCE
from field_response.common import require
from nonbonded.identity import digest, hashtext, save

SPEC = "b0efc2822b51781b820a823af009741bc974d8975951aa6c0e776345011330a3"
LIMITS = {"fit": 1024, "dev": 256}


def registered_partition(group):
    """Validate an authenticated pre-migration identifier only."""
    if int(group[:8], 16) / 2**32 >= 0.8:
        return "historical"
    return "dev" if int(hashtext("dev125|" + group), 16) % 5 == 0 else "fit"


def roster(data):
    seen, counts, _, _ = spice.scan(data)
    roles = spice.index()
    require({r["group"] for r in seen.values()} == roles.keys(), "SPICE registry drift")
    for r in seen.values():
        side = spice.partition(r["group"], roles)
        if side in LIMITS and not registry.allowed(
            r["group"], registry.FIT if side == "fit" else registry.HELD
        ):
            side = "mixed"
        r["split"] = side
    return seen, counts


def choose(seen):
    groups = set()
    used = []
    for split, cap in LIMITS.items():
        for net in (-1, 1, 0):
            candidates = [v for v in seen.values() if v["split"] == split and v["net"] == net]
            n = 0
            for item in sorted(candidates, key=lambda r: hashtext("fit125|" + r["uid"])):
                if item["group"] in groups:
                    continue
                groups.add(item["group"])
                used.append(item)
                n += 1
                if n >= cap:
                    break
            print(split, net, len(candidates), n, flush=True)
    require(
        len(used) == len(groups)
        and all(spice.partition(r["group"]) == r["split"] in LIMITS for r in used),
        "Training roster integrity",
    )
    return used


def run(root, source):
    require(
        digest(root / "evidence/spec.md") == SPEC and digest(source) == SOURCE, "Unverified source"
    )
    require(not (root / "records/roster.json").exists(), "Keep the signed roster intact")
    with h5py.File(source, "r") as f:
        seen, counts = roster(f)
    counts.update(r["split"] for r in seen.values())
    print(counts)
    rows = choose(seen)
    blocked = sorted({v["group"] for v in seen.values()})
    print(
        save(
            root / "records/roster.json",
            dict(
                spec=SPEC,
                source=SOURCE,
                program=digest(__file__),
                molpy=mp.__version__,
                counts=counts,
                records=rows,
                blocked=blocked,
                native_index=spice.INDEX,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    run(a.root, a.source)
