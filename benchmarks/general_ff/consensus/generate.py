"""Freeze the graph-only input list and generated conformations before evaluation."""

from __future__ import annotations

import argparse
import multiprocessing
import time
from collections import Counter
from pathlib import Path

import scaffold_registry as registry
from consensus.coordinates import MOLPY, SEEDS, diversity, embed
from medium.validate_reference import checked, digest, read
from train import save_json

PROTOCOL = "f1f256bb47d7c924ad03079d5bef5401b90c681a654386f46f0b6f85af21cf02"
BOOKS = {
    "09": "c1af7b9844806c6ad83b5ca4c0a1d333f36b2f86c7ca8d16832b4c0f86a99dc5",
    "10": "219efefdc6b3e869d19dd76fd5a5fab2db21c631a233f41617bde985cc96e278",
    "19": "b5cf42c66381aa2c82ab6b9b3ae1310f1fd40293e853d64b1d372fd009461154",
}
SIZES = {"09": 48, "10": 96, "19": 528}


def cases(scale, route, geometry):
    result = []
    for label, folder in (
        ("09", scale / "external"),
        ("10", route / "probes"),
        ("19", geometry / "probes"),
    ):
        selection = read(checked(folder / "selection.json", BOOKS[label]))
        if not registry.original(selection):
            raise ValueError("Wrong registered selection")
        for r in selection["records"]:
            if label == "19" or bool(r["alt"]):
                result.append(
                    dict(
                        source=label,
                        **{key: r[key] for key in ("uid", "group", "net", "smiles", "band", "z")},
                    )
                )
    if Counter(r["source"] for r in result) != SIZES or any(
        len(set(r[k] for r in result)) != 672 for k in ("group", "uid")
    ):
        raise ValueError("Selection or overlap changed")
    return result


def summarize(rows, views):
    out = {}
    for k in SIZES:
        part = [r for r in rows if r["source"] == k]
        records = [views[r["uid"]] for r in part]
        reasons = Counter(p["reason"] or "valid" for poses in records for p in poses)
        counts = Counter(sum(t["x"] is not None for t in poses) for poses in records)
        distinct = Counter(
            diversity(r["z"], [p["x"] for p in poses if p["x"] is not None])
            for r, poses in zip(part, records, strict=True)
        )
        out[k] = dict(
            samples=dict(reasons),
            successes={str(k): v for k, v in counts.items()},
            distinct={str(k): v for k, v in distinct.items()},
        )
    return out


def run(a):
    start = time.monotonic()
    checked(a.root / "initial-spec.md", PROTOCOL)
    rows = cases(a.scale, a.route, a.geometry)
    store = a.root / "analysis"
    if (store / "generation.json").exists():
        raise FileExistsError("Conformers are already sealed")
    save_json(rows, store / "graphs.json")
    # No coordinates, model outputs or quantum data are sent to workers.
    views = {}
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for i, (r, group) in enumerate(
            zip(rows, pool.imap(embed, (r["smiles"] for r in rows)), strict=True), 1
        ):
            views[r["uid"]] = group
            if i % 100 == 0:
                print(i, round(time.monotonic() - start, 2), flush=True)
    timing = time.monotonic() - start
    groups = summarize(rows, views)
    save_json(views, store / "views.json")
    note = dict(
        protocol=PROTOCOL,
        inputs=BOOKS,
        molpy=MOLPY,
        seeds=SEEDS,
        workers=a.workers,
        seconds=timing,
        graphs=digest(store / "graphs.json"),
        coordinates=digest(store / "views.json"),
        groups=groups,
        source={k: digest(Path(__file__).with_name(k)) for k in ("generate.py", "coordinates.py")},
    )
    save_json(note, store / "generation.json")
    print(groups, digest(store / "generation.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "scale", "route", "geometry"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(p.parse_args())
