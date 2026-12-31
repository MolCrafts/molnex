"""Retrospective domains and exact reuse of the previous signed baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cross_domain import comparison, rescore
from generalization import history
from nonbonded.identity import digest, read
from nonbonded.transfer import SITES

SPEC = "c690d480d66bf4a99fc007946c716bded5befb3b403431f9e538de60ca1d7ef5"
PAST = {
    "des": "faf6e7ec801f2cc1ffc84218bc0dc29f5966c66c5928a0b403c2d70da8d0a774",
    "splinter": "fe61457fd62542c82fd85a85b0216ba0375515e6a12312b7b2c8d9b99707407c",
    "atlas": "0293ddd76ba68c5b67e38821c56abd8de55c1cf9bdd9fc147e9e222d54561d1c",
}
SIZES = {
    "des": ((230, 19470), (211, 18927), 19826, 244),
    "atlas": ((1657, 12219), (1250, 9292), 15407, 2160),
    "splinter": ((8793, 1608792), (8764, 1605726), 1608792, 8793),
}
GRAPHS = {"des": 147, "splinter": 319, "atlas": 250}
ELEMENTS = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for k in "trial force physical root base production earlier coordinates weights dest".split():
        p.add_argument(k, type=Path)
    p.add_argument("name", choices=PAST)
    p.add_argument("--shards", type=int, default=1)
    return p


def inputs(a):
    name = a.name
    if digest(a.dest / "evidence/spec.md") != SPEC or not 1 <= a.shards <= 16:
        raise ValueError("Invalid transfer protocol")
    folder = a.trial / "retrospective"
    old = read(folder / (name + "-results.json"), PAST[name])
    meta = read(folder / (name + ".json"), old["readout"])
    path = folder / (name + ".npz")
    if (
        meta["panel"] != name
        or meta["original"] != comparison.OUTPUTS[name]
        or digest(path) != meta["arrays"]
        or any(meta[k] != v for k, v in history.releases(a).items())
    ):
        raise ValueError("Changed historical arrays")
    d, masks, desc = history.inputs(a, name)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) & set(d):
            raise ValueError("Replaced labels")
        d.update(dict(f))
    counts = tuple(
        (len(np.unique(d["pid"][masks[k]])), int(masks[k].sum())) for k in ("primary", "common")
    )
    live = np.logical_or.reduce(list(masks.values()))
    if (
        counts != SIZES[name][:2]
        or live.sum() != SIZES[name][2]
        or not np.all(masks["common"] <= masks["primary"])
        or not all(np.array_equal(np.isfinite(d[k]), live) for k in ("cp", "induced", "s30", "p30"))
    ):
        raise ValueError(("Incorrect domain", name, counts, int(live.sum())))
    return d, masks, desc, old, live


def chunks(a, d, desc, live):
    # SPLINTER has one continuous block per ordered record. Open only this shard.
    if a.name == "splinter":
        sites = read(a.production / "contacts/sites.json", SITES)["tables"]
        registry = {
            f"{family}/{k}": t for family, models in sites.items() for k, t in models.items()
        }
        offset = 0
        for j, r in enumerate(desc):
            end = offset + r["n"]
            if j % a.shards == a.index:
                _, x, _ = next(rescore.legacy_groups(sites, [r], a.coordinates))
                pos = np.arange(offset, end)
                if len(x) != len(pos) or not np.all(d["pid"][pos] == j) or not live[pos].all():
                    raise ValueError("Coordinate or ID mismatch")
                yield j, pos, [registry[r[k]] for k in ("left", "right")], x
            offset = end
        if offset != len(live) or len(desc) != SIZES[a.name][-1]:
            raise ValueError("Incomplete SPLINTER roster")
        return
    all_pos = np.arange(len(live))
    for j, (take, pair, x, _) in enumerate(history.chunks(a, a.name, d, desc)):
        if j % a.shards == a.index:
            pos = all_pos[take]
            if len(x) != len(pos) or not live[pos].all():
                raise ValueError("Invalid support")
            yield j, pos, pair, x
