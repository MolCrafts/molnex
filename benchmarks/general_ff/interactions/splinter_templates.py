"""Build ordered monomer graphs and audit scaffold overlap without any model weights."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from copy import copy
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from chemistry import features, group_key, mapped_mol
from packed import sha
from reference import ELEMENTS
from train import read_json, save_json

DOI = "10.6084/m9.figshare.22196992.v1"
SIDES = ("prot", "lig")
EXCLUDED = "923eff5f047452b194e5ea47f140c101"


def one(frame):
    name = frame.meta.get("title", "")
    m = chemistry.sdf_graph(frame)
    if not name or "_" in name or m.topology().n_components != 1:
        raise ValueError("Unexpected monomer identifier or disconnected graph")
    coords = m.coords
    if not np.isfinite(coords).all():
        raise ValueError("Invalid template geometry")
    z = chemistry.numbers(m)
    q = chemistry.net_charge(m)
    single = len(z) == 1
    if single and (z[0], q) not in ((11, 1), (17, -1)):
        raise ValueError("Unexpected fixed atomic ion")
    if not single and not set(z) <= set(ELEMENTS):
        raise ValueError("Unsupported chemistry")
    group = group_key(m)
    u = copy(m)
    mp.core.AtomMap.identity(u.n_atoms).assign(u)
    mapped = mp.io.smiles.write_smiles(
        u, canonical=False, hydrogens="organic_subset", include_stereo=True
    )
    pairs = m.topology().bonds().tolist()
    if not single:
        m2 = mapped_mol(mapped)
        if group_key(m2) != group or chemistry.numbers(m2) != z:
            raise ValueError("Incorrect template order or scaffold")
        original = features(m)
        restored = features(m2)
        for k in ("node", "formal", "equivalent"):
            np.testing.assert_array_equal(original[k], restored[k], err_msg=name)

        def bonds(g):
            return {tuple(sorted(p)): tuple(e) for p, e in zip(g["pairs"], g["edge"], strict=True)}

        if bonds(original) != bonds(restored):
            raise ValueError("Mapped SMILES bond mismatch")
    elements = m.to_frame()
    mp.Element.fill_symbols(elements)
    return dict(
        name=name,
        x=coords.tolist(),
        z=z,
        symbols=elements["atoms"]["element"].tolist(),
        net=q,
        single=single,
        smiles=mapped,
        group=group,
        pairs=pairs,
    )


def collect(source):
    data = {}
    for side, expected in zip(SIDES, (31, 306), strict=True):
        with mp.io.sdf.SdfReader(source / (side + "_monomers.sdf")) as records:
            items = [one(frame) for frame in records]
        data[side] = {v["name"]: v for v in items}
        if len(data[side]) != len(items) or len(items) != expected:
            raise ValueError("Missing or duplicated monomer")
    return data


def overlap(data, split):
    groups = {row["group"] for side in data.values() for row in side.values()}
    flags = {}
    parent = read_json(split / "extension/census.json")
    parts = {"split.tsv": parent["original"], "extension/census.tsv": parent["files"]}
    book = read_json(split / "census/manifest.json")
    for i in range(1, 8):
        marker = split / f"census/{i}/manifest.json"
        if sha(marker) != book["shards"][str(i)]:
            raise ValueError("Changed shard manifest")
        parts[f"census/{i}/census.tsv"] = read_json(marker)["files"]
    size = used = 0
    for rel, digest in parts.items():
        if sha(split / rel) != digest:
            raise ValueError("Changed split file")
        with (split / rel).open() as f:
            for line in f:
                uid, group, flag, *_ = line.split()
                size += 1
                if uid == EXCLUDED:
                    continue
                learn = flag == ("0" if rel == "split.tsv" else "train")
                used += learn
                if group not in groups:
                    continue
                state = "trained" if learn else "reserved"
                if flags.setdefault(group, state) != state:
                    raise ValueError("Overlapping train and held scaffolds")
    if (size, used) != (3082151, 2438720):
        raise ValueError("Incomplete split")
    counts = {}
    for name, rows in data.items():
        for row in rows.values():
            row["overlap"] = flags.get(row["group"], "absent")
        counts[name] = dict(Counter(r["overlap"] for r in rows.values() if not r["single"]))
    counts["groups"] = dict(Counter(flags.get(g, "absent") for g in groups))
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("split", type=Path)
    args = p.parse_args()
    source = args.folder / "source"
    manifest = read_json(source / "article.json")
    sums = {r["name"]: r["computed_md5"] for r in manifest["files"]}
    files = {}
    for side in SIDES:
        path = source / (side + "_monomers.sdf")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != sums[path.name]:
                raise ValueError("SDF integrity failure")
        files[path.name] = sha(path)
    if manifest["doi"] != DOI:
        raise ValueError("Unexpected corpus")
    data = collect(source)
    counts = overlap(data, args.split)
    result = dict(
        doi=DOI, files=files, split=sha(args.split / "training.json"), overlap=counts, monomers=data
    )
    save_json(result, args.folder / "templates.json")
    print("overlap", counts)


if __name__ == "__main__":
    main()
