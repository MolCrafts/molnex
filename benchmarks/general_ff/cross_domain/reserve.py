"""Seal the cross-domain geometry and graph roster before any model evaluation."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import molpy as mp

from cross_domain.atlas import SETS, SPEC
from nonbonded.identity import digest, explicit, hashtext, native_pair, pair, read, save
from nonbonded.panel_des import bare
from nonbonded.sources import SPLIT, inventory
from nonbonded.split import SPLINTER, known

ATLAS = "5672e670a224b6082f4b18c37397cd439fd2f066275f9f4f10911cfd3b0b25b2"


@lru_cache(None)
def skeleton(key):
    source = mp.perceive.add_hydrogens(explicit(key))
    frame = source.to_frame()
    mp.Element.fill_symbols(frame)
    symbols = frame["atoms"]["element"].tolist()
    m = bare(symbols, source.topology().bonds().tolist())
    return mp.io.smiles.write_smiles(
        m, canonical=True, hydrogens="explicit_all", include_stereo=False
    )


def skeleton_id(k):
    return hashtext(pair(*[skeleton(v) for v in k.split("\n")]))


def assign(root, base, old):
    data = read(root / "records/atlas.json", ATLAS)
    if (
        digest(root / "records/atlas.npz") != data["arrays"]
        or digest(root / "evidence/acceptance.md") != SPEC
    ):
        raise ValueError("Different data source")
    all25, _ = inventory(base)
    all23 = known(old)
    previous = all23 | {native_pair(item) for item in all25["labels"].values()}
    broad = {skeleton_id(v) for v in previous}
    cat = data["catalog"]
    labels = {}
    splits = {}
    for row in data["records"]:
        a, b = (cat[row[k]]["key"] for k in ("left", "right"))
        full = pair(a, b)
        k = hashtext(full)
        if k != row["pair"] or labels.setdefault(k, full) != full:
            raise ValueError("Pair identity")
        role = (
            "used"
            if native_pair(full) in previous
            else "same_connectivity"
            if skeleton_id(full) in broad
            else "independent"
        )
        splits[k] = role
    report = {}
    for name in ("total", *SETS.keys()):
        rows = [v for v in data["records"] if name == "total" or v["label"] == name]
        excluded = sum(name == "total" or v["label"] == name for v in data["missing"])
        g = dict(excluded=excluded)
        for split in ("independent", "used", "same_connectivity"):
            subset = [v for v in rows if splits[v["pair"]] == split]
            g[split] = dict(
                rows=len(subset),
                pairs=len({r["pair"] for r in subset}),
                curves=len({r["curve"] for r in subset}),
            )
        report[name] = g
        print(name, g["independent"], flush=True)
    roster = dict(
        atlas=ATLAS,
        prior=[SPLIT, SPLINTER],
        labels=labels,
        splits=splits,
        report=report,
        acceptance=SPEC,
        catalog=save(root / "records/catalog.json", cat),
        program=digest(Path(__file__)),
    )
    print(save(root / "records/reserve.json", roster), report["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "old"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    assign(a.root, a.base, a.old)
