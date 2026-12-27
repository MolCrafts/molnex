"""Reopen signed geometries and expose the selected groups with no score data by default."""

from __future__ import annotations

import numpy as np

from nonbonded.identity import digest, read

SPLIT = "4fa36d4e88916ff0ca1894dba27d6759757699f629770e1ac00d93345789ef5e"
PRIMARY = {"fit", "dev"}
HELD = {"test", "overlap", "fig"}


def inventory(root):
    book = read(root / "records/split.json", SPLIT)
    return book, read(root / "records/catalog.json", book["catalog"])


def groups(root, name, *, choose=None, labels=False, unsealed=False):
    if (choose is None or not set(choose) <= PRIMARY) and labels and not unsealed:
        raise ValueError("Confirmation data require frozen parameters")
    folder = root / "records"
    b, cat = inventory(root)
    records = read(folder / (name + ".json"), b["panels"][name])
    path = folder / (name + ".npz")
    if digest(path) != records["arrays"]:
        raise ValueError(path)
    with np.load(path, allow_pickle=False) as f:
        coords = f["coords"]
        info = {k: f[k] for k in f.files if k != "coords"} if labels else {}
    for i, (raw, meta) in enumerate(zip(records["groups"], b["rosters"][name], strict=True)):
        if choose is not None and meta["split"] not in choose:
            continue
        spec = dict(**raw, **meta, record=i)
        m = sum(len(cat[raw[k]]["z"]) for k in ("left", "right"))
        f0 = raw["start"]
        atom = meta["atom_start"]
        n = raw["n"]
        yield (
            spec,
            coords[atom : atom + n * m].reshape(n, m, 3),
            {k: v[f0 : f0 + n] for k, v in info.items()},
        )


def templates(root):
    result = {}
    for name in ("des", "fig"):
        _, cat = inventory(root)
        for g, x, _ in groups(root, name):
            l, r = g["left"], g["right"]
            n = len(cat[l]["z"])
            for uid, xyz in ((l, x[0, :n]), (r, x[0, n:])):
                if uid not in result:
                    result[uid] = xyz
    if set(cat) != set(result):
        raise ValueError("Missing monomer")
    return result
