"""Bind all frames of the same unordered pair to one split before computing errors."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from nonbonded.identity import (
    digest,
    explicit,
    hashtext,
    key,
    native_key,
    pair,
    read,
    save,
    split_key,
)
from nonbonded.panel_des import SOURCE as DES
from nonbonded.panel_fig import SOURCE as FIG

SPLINTER = "d5e8187148f5059ab2e3622a495d5833a042435878dfadccb41611ca37d3d691"
SPEC = "c143d88804ba35a3e6dad7a61d092d734cca2d6aa1149f31f4d0a748c2f548c8"


def known(base):
    old = read(base / "records/pairs.json", SPLINTER)
    raw = read(base / "records/catalog.json", old["catalog"])
    canon = {uid: key(explicit(row["smiles"])) for uid, row in raw.items() if "/" in uid}
    return {pair(canon[r["left"]], canon[r["right"]]) for r in old["pairs"]}


def allocate(root, base):
    if digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Different protocol")
    folder = root / "records"
    prior = known(base)
    catalog = {}
    panels = {}
    labels = {}
    totals = {}
    rosters = {}
    records = Counter()
    n = Counter()
    ext = set()
    for name, source in [("fig", FIG), ("des", DES)]:
        path = folder / (name + ".json")
        b = read(path)
        panels[name] = digest(path)
        if b["source"] != source or digest(path.with_suffix(".npz")) != b["arrays"]:
            raise ValueError("Different inputs")
        for uid, r in b["catalog"].items():
            if catalog.setdefault(uid, r) != r:
                raise ValueError(uid)
        roster = []
        atoms = pos = 0
        for g in b["groups"]:
            a, c = [catalog[g[k]] for k in ("left", "right")]
            k = pair(native_key(a["key"]), native_key(c["key"]))
            s = "fig" if name == "fig" else split_key(k, prior | ext)
            if name == "fig":
                ext.add(k)
            tag = hashtext(k)
            assert labels.setdefault(tag, k) == k
            if g["start"] != pos or g["n"] < 1:
                raise ValueError("Discontinuous frame order")
            if tag in totals and name in totals[tag] and totals[tag][name] != s:
                raise ValueError("Leakage")
            totals.setdefault(tag, {})[name] = s
            roster.append(dict(split=s, pair=tag, atom_start=atoms))
            n[s] += g["n"]
            records[s] += 1
            pos += g["n"]
            atoms += g["n"] * (len(a["z"]) + len(c["z"]))
        rosters[name] = roster
        if atoms != b["atoms"] or pos != b["rows"]:
            raise ValueError("Wrong row length")
    books = {s: {k for k, v in totals.items() if s in v.values()} for s in n}
    for name in ("fit", "dev", "test"):
        if any(books[name] & v for k, v in books.items() if k != name):
            raise ValueError("Identity conflict")
    groups = {s: dict(pairs=len(books[s]), records=records[s], frames=n[s]) for s in n}
    molecules = {
        s: set(a for k in ks for a in labels[k].split("\n")) for s, ks in books.items()
    }
    for s, keys in books.items():
        groups[s].update(
            monomers=len(molecules[s]),
            novel_monomers=len(molecules[s] - molecules["fit"]),
            pairs_novel_fragment=sum(
                not set(labels[k].split("\n")) <= molecules["fit"] for k in keys
            ),
        )
    info = dict(
        acceptance=SPEC,
        catalog=save(folder / "catalog.json", catalog),
        panels=panels,
        rosters=rosters,
        labels=labels,
        groups=groups,
        prior=len(prior),
        overlap_fig_des=len(books.get("overlap", set()) & books["fig"]),
        overlap_prior_des=len(books.get("overlap", set()) & {hashtext(k) for k in prior}),
        splinter=SPLINTER,
    )
    print(save(folder / "split.json", info), len(catalog), len(labels))
    print(groups, info["overlap_fig_des"], info["overlap_prior_des"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    allocate(a.root, a.base)
