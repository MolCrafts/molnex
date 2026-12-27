"""Carry just the grouping metadata needed to audit the held errors and geometry flags."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from coverage_report import read_all

from conditioned.train_adapter import SELECTION
from medium.scaffold_summary import DIAGNOSTIC, SYMBOLS, split, unique_index
from medium.validate_reference import checked, digest, panels, read
from train import save_json


def collect(root, scale, route, challenge):
    book, base = read_all(scale)
    old = {r[3].encode() for r in read(checked(scale / "diagnostic.json", DIAGNOSTIC))["records"]}
    for _, (_, rows) in panels(root / "prior", route, challenge).items():
        old.update(r["group"].encode() for r in rows)
    new = {
        r["group"].encode()
        for r in read(checked(root / "probes/selection.json", SELECTION))["records"]
    }
    keep = split(base, book["tags"], old, new)
    if len(new) != 528 or sum(keep) != 222108:
        raise ValueError("Scaffold filters changed")
    data = root / "coverage"
    coverage = read(data / "report.json")
    matrix = read(checked(data / "manifest.json", coverage["manifest"]))
    edges = read(root / "geometry/report.json")
    ids = []
    alarms = []
    offset = 0
    for i in range(8):
        with np.load(checked(data / f"{i}.npz", matrix["parts"][str(i)])) as f:
            rows = f["results"]
        with np.load(checked(root / f"geometry/{i}.npz", edges["files"][str(i)])) as f:
            geo = f["records"]
        np.testing.assert_array_equal(rows["uid"], geo["uid"])
        np.testing.assert_array_equal(base["net"][offset : offset + len(rows)], geo["net"])
        ids.extend(rows["uid"])
        length = geo["distances"]
        mask = (length[:, 0] < 0.4) | (length[:, 1] > 4.0) | (length[:, 2] < 0.35)
        for k in np.flatnonzero(mask):
            r = geo[k]
            alarms.append(
                dict(
                    uid=r["uid"].decode(),
                    shard=i,
                    net=int(r["net"]),
                    distance=r["distances"].tolist(),
                    pair=r["pair"].tolist(),
                    scores=rows["scores"][k].tolist(),
                    correction_e=float(rows["rms_correction"][k]),
                )
            )
        offset += len(rows)
    np.testing.assert_array_equal(ids, base["uid"])
    group, count = unique_index(base["group"])
    if len(count) != 120830 or len(alarms) != 80:
        raise ValueError("Different held subset")
    folder = root / "grouping"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / "index.npz",
        scaffold=group.astype("i4"),
        elements=base["elements"].astype("u2"),
        outside=keep,
    )
    save_json(alarms, folder / "rejected.json")
    summary = dict(
        code=digest(Path(__file__)),
        index=digest(folder / "index.npz"),
        rejected=digest(folder / "rejected.json"),
        coverage=digest(data / "report.json"),
        geometry=digest(root / "geometry/report.json"),
        order=book["order"],
        symbols=SYMBOLS,
    )
    save_json(summary, folder / "manifest.json")
    print(len(ids), len(count), len(alarms), digest(folder / "manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "scale", "route", "challenge"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    collect(args.root, args.scale, args.route, args.challenge)
