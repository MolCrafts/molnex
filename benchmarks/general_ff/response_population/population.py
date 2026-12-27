"""Rebuild the #32 population, including flagged geometries and all charge states."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
import scaffold_spice as spice
from compact_response import readout
from deformation import dataset, response, roster
from deformation_check import forecast
from field_response.common import require
from nonbonded.identity import digest, save

SPEC = "07642fee49c68ae509e40b0c1206f145c7374547d9ae1ddc03daecbbcc4d8512"


def choose(entries, blocked=frozenset()):
    seen = set()
    flags = []
    for r in entries:
        ok = (
            r["geometry"]["frames"] == 0
            and abs(r["net"]) <= 1
            and r["group"] not in seen
            and r["group"] not in blocked
        )
        if ok:
            seen.add(r["group"])
        flags.append(ok)
    return flags


def run(a):
    require(
        digest(a.root / "evidence/spec.md") == SPEC and digest(a.hdf5) == roster.SOURCE,
        "Wrong split or source",
    )
    response.chosen(a.dev)
    readout.restore(a.compact)
    require(
        not any((a.root / "records" / f"population.{s}").exists() for s in ("json", "npz")),
        "Keep the signed population intact",
    )
    blocked = registry.project(t["group"] for t in dataset.inputs(a.dev))
    blocked.update(registry.native(r["group"]) for r in forecast.panel(a.panel))
    blocked.update(
        g
        for g, mask in spice.index().items()
        if mask != spice.HISTORY or not registry.allowed(g, registry.HELD)
    )
    start = offset = 0
    xyz = []
    values = []
    with h5py.File(a.hdf5, "r") as f:
        all_records, _, _, _ = spice.scan(f)
        # Reconstruct every signed row. Mixed groups remain visible in the audit
        # but can never be chosen as an independent representative.
        entries = list(spice.history(all_records).values())
        print(len(entries), len(set(t["group"] for t in entries)), flush=True)
        for j, r in enumerate(entries):
            x, y, qa = dataset.inspect(f[r["uid"]], r)
            n, k, _ = x.shape
            r.update(offset=offset, start=start, geometry=qa["geometry"])
            offset += n * k
            start += n
            xyz.append(x.reshape(-1, 3))
            values.append(y)
            if j % 1000 == 0:
                print(j, start, flush=True)
    require(
        start == 269621
        and len(entries) == 5397
        and len({t["rank"] for t in entries}) == len(entries),
        "Different historical population",
    )
    flags = choose(entries, blocked)
    require(
        not blocked.intersection(r["group"] for r, ok in zip(entries, flags, strict=True) if ok),
        "Overlapping evaluation graph",
    )
    for r, b in zip(entries, flags, strict=True):
        r["primary"] = b
    dst = a.root / "records/population.npz"
    np.savez(dst, coords=np.concatenate(xyz), dipoles=np.concatenate(values))
    counts = Counter(str((t["net"], t["geometry"]["frames"] == 0, t["primary"])) for t in entries)
    print(counts)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                source=roster.SOURCE,
                spec=SPEC,
                program=digest(__file__),
                partition=digest(roster.__file__),
                reader=digest(dataset.__file__),
                molpy=mp.__version__,
                arrays=digest(dst),
                trial=response.COEFFICIENTS,
                compact=readout.FITTED,
                counts=counts,
                native_index=spice.INDEX,
                mixed_or_prior=sum(t["group"] in blocked for t in entries),
                graphs=entries,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "hdf5", "dev", "compact", "panel"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
