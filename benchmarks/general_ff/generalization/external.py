"""Reproduce both external force fields on the selected 27 panels using unmodified kernels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from official_pairs import DATA
from spherical import cross_distances

from generalization import panels
from nonbonded.identity import digest, save
from rigid_force import upstream


def point(names, d, key):
    tables = [DATA["tables"][k][key] for k in names]
    if not all("params" in t for t in tables):
        return np.full(len(d), np.nan)
    qa, qb = (np.array(t["params"]["q"]) for t in tables)
    return (332.0637141491396 * qa[:, None] * qb / d).sum((1, 2))


def external(root, des, name, runs):
    stamps = panels.locks(name, runs)
    flags = upstream.prepare(root, "panel", panels.OFFICIAL)
    if flags["catalog"] != panels.PANEL:
        raise ValueError("Changed official models")
    entries = []
    worst = np.zeros(7)
    for j, (g, x) in enumerate(panels.groups(root, des, name, stamps)):
        names = [g["left"], g["right"]]
        d = cross_distances(x, len(DATA["catalog"][names[0]]["z"]))
        scores, checks = upstream.evaluate(names, x)
        if not np.isfinite(scores[:, 0]).all():
            raise ValueError("Unsupported FF-26 in panel")
        worst = np.maximum(worst, checks)
        vals = dict(zip(upstream.FIELDS, scores.T, strict=True))
        vals.update(
            ff_q=point(names, d, "ff"),
            pol_q=point(names, d, "pol"),
            pid=np.full(len(x), j),
            pair=np.full(len(x), g["pair"]),
            nearest=d.min((1, 2)),
        )
        entries.append(vals)
        if len(entries) % 128 == 0:
            print(name, len(entries), worst, flush=True)
    full = {k: np.concatenate([m[k] for m in entries]) for k in entries[0]}
    live = np.isfinite(full["pol_total"])
    for key, value in full.items():
        if key == "pair":
            continue
        active = (
            live
            if key.startswith("pol_") or key in upstream.FIELDS[2:7]
            else np.ones(len(live), bool)
        )
        if not np.array_equal(np.isfinite(value), active):
            raise ValueError("Missing official outputs")
    dst = root / "evaluation" / (name + "-official.npz")
    dst.parent.mkdir(exist_ok=True)
    np.savez(dst, **full)
    meta = dict(
        input=panels.OFFICIAL,
        releases=stamps,
        name=name,
        program=digest(Path(__file__)),
        external=digest(Path(upstream.__file__)),
        roster=digest(Path(panels.__file__)),
        arrays=digest(dst),
        maxima=worst.tolist(),
        frames=len(live),
        pol_frames=int(live.sum()),
        pairs=len(entries),
        pol_pairs=len(np.unique(full["pid"][live])),
    )
    print(meta, save(dst.with_suffix(".json"), meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "des"):
        p.add_argument(k, type=Path)
    p.add_argument("name", choices=tuple(panels.SIZES))
    p.add_argument("release")
    for k in ("forces", "cloud"):
        p.add_argument("--" + k, nargs=2, metavar=("ROOT", "RELEASE"))
    a = p.parse_args()
    runs = {"27A": (a.root, a.release)}
    for k, v in (("30A", a.forces), ("31B", a.cloud)):
        if v:
            runs[k] = (Path(v[0]), v[1])
    external(a.root, a.des, a.name, runs)
