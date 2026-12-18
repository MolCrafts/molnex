"""Authenticate the three molecular panels and their independent quantum references."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import qm_provenance

PANELS = {
    "primary": "0a98edc4d3d88497e5da38c9e5bd3505c4cd3a1cf17201911e60518947d005c2",
    "legacy": "2b0b2f50fce8c169e3ccd14c06a051ef6cae8ceb90fafc4e5f620bbfd28437f0",
    "challenge": "4c37ae4df06d9a981feca89ffac76229b2b2aef1d3bb9d97d3c94ad72ed31f84",
}
SELECTION = "ea572ead1f93542d564e4b854930b67529eb301260dc7f4676825e390ea8945c"
CALC = qm_provenance.ARCHIVED
BANDS = {
    **{f"{s}_{q}": 96 for s in ("small", "medium") for q in (-1, 0, 1)},
    **{f"large_{q}": 32 for q in (-1, 0, 1)},
    "double_-2": 32,
    "double_2": 32,
}
COUNTS = {"primary": (736, 0), "legacy": (288, 96), "challenge": (160, 0)}
SCALES = ("1.0", "1.2", "1.6", "2.0")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected digest for {path}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def panels(root, route, challenge):
    books = {}
    uid = set()
    groups = set()
    for name, path in (("primary", root), ("legacy", route), ("challenge", challenge)):
        folder = path / "probes"
        book = read(checked(folder / "panel.json", PANELS[name]))
        records = book["records"]
        checked(folder / "selection.json", book["selection"])
        checked(folder / "points.npz", book["points_sha256"])
        if (
            tuple(map(str, book["scales"])) != SCALES
            or book["grid_level"] != 4
            or (len(records), sum(bool(r["alt"]) for r in records)) != COUNTS[name]
        ):
            raise ValueError(name)
        if name == "primary" and (
            book["selection"] != SELECTION or Counter(r["band"] for r in records) != BANDS
        ):
            raise ValueError("Unregistered primary panel")
        for r in records:
            if r["uid"] in uid or r["group"] in groups:
                raise ValueError("Panel scaffold leakage")
            uid.add(r["uid"])
            groups.add(r["group"])
        books[name] = (folder, records)
    return books


def frames(name, records):
    for r in records:
        which = name
        if name == "primary" and not r["band"].startswith(("small_", "medium_")):
            which = "stress"
        yield which, r, r["uid"] + "_base", r["x"]
        if r["alt"]:
            if name != "legacy":
                raise ValueError("Only the historical panel has second conformations")
            yield "alternate", r, r["uid"] + "_alt", r["alt"]["x"]


def inspect_case(name, r, x, grids, ref, *, calculator=None):
    x = np.asarray(x)
    if (
        x.shape != (len(r["z"]), 3)
        or not np.isfinite(x).all()
        or np.max(np.abs(x.mean(0))) > 1e-9
        or str(ref["panel_hash"]) != PANELS[name]
        or str(ref["version"]) != "2.15.1"
        or np.shape(ref["dipole"]) != (3,)
        or not np.isfinite([float(ref["energy"]), *ref["dipole"]]).all()
    ):
        raise ValueError("Invalid quantum reference " + r["uid"])
    info = dict(points=0, net=r["net"], band=r["band"], seconds=float(ref["seconds"]))
    if name != "legacy":
        diff = abs(float(ref["electrons"]) - (sum(r["z"]) - r["net"]))
        qm_provenance.calculator(ref, calculator)
        if (
            bool(ref["iodine"]) != (53 in r["z"])
            or not diff < 1e-6
            or not np.isfinite(float(ref["homo"]))
        ):
            raise ValueError("Invalid electronic data " + r["uid"])
        info.update(
            electron_error=diff,
            positive_homo=bool(ref["homo"] > 0),
            homo=float(ref["homo"]),
            newton=bool(ref["newton"]),
        )
    if set(grids) != set(SCALES):
        raise ValueError("Incomplete surfaces")
    for s, points in grids.items():
        y = ref[s]
        if (
            points.shape != (len(y), 3)
            or y.shape != (len(y),)
            or len(y) < 1
            or not np.isfinite(points).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(f"Invalid surface {s} for {r['uid']}")
        info["points"] += len(y)
    return info


def audit(books, *, partial=False):
    out = {}
    for name, (folder, records) in books.items():
        calculator = None
        with np.load(folder / "points.npz") as store:
            for subset, r, key, x in frames(name, records):
                path = folder / (key + ".npz")
                if partial and not path.is_file():
                    continue
                grids = {s: store[key + "_" + s] for s in SCALES}
                marker = digest(path)
                with np.load(path) as ref:
                    if name != "legacy":
                        calculator = qm_provenance.calculator(ref, calculator)
                    info = inspect_case(name, r, x, grids, ref, calculator=calculator)
                out[key] = dict(sha256=marker, subset=subset, **info)
    stats = {}
    for subset, total in {
        "primary": 576,
        "stress": 160,
        "legacy": 288,
        "alternate": 96,
        "challenge": 160,
    }.items():
        block = [x for x in out.values() if x["subset"] == subset]
        if not partial and len(block) != total:
            raise ValueError("Missing quantum references")
        stats[subset] = dict(
            completed=len(block),
            expected=total,
            points=sum(r["points"] for r in block),
            newton=sum(r["newton"] for r in block if "newton" in r),
            positive_homo=dict(Counter(r["band"] for r in block if r.get("positive_homo"))),
            max_electron_error=max(
                (r["electron_error"] for r in block if "electron_error" in r), default=None
            ),
        )
    return dict(partial=partial, panels=PANELS, groups=stats, references=out)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("route", type=Path)
    p.add_argument("challenge", type=Path)
    return p


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    result = audit(panels(a.root, a.route, a.challenge), partial=a.partial)
    output = a.root / "analysis"
    output.mkdir(exist_ok=True)
    path = output / ("reference_progress.json" if a.partial else "references.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["groups"])
