"""Recover all four SAPT0 decompositions from the original XYZ headers."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from frozen_coulomb import PANEL
from penetration_eval import poses
from splinter_prepare import KINDS, TEMPLATES, digest, fields, load, records, save
from splinter_score import AUDIT

from medium.contacts import prior

MATCHED = "58c21389ff3da1e17aca72de9a7dbfe57465aa72db52f5bf37a053efc217ba8d"


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "base", "cache", "earlier", "matched"):
        p.add_argument(k, type=Path)
    return p


def geometries(a, i, pairs, old):
    if i < 0:
        panel = load(a.earlier / "probes/panel.json", PANEL)
    else:
        audit = load(a.base / "audit.json", AUDIT)
        f = f"archive-{i}.json"
        blocks = load(a.base / "audit" / f, audit["files"][f])["blocks"]
    start = 0
    for j, p in enumerate(pairs):
        stop = start + p["n"]
        sl = slice(start, stop)
        if i < 0:
            case = panel["cases"][j]
            if (p["left"], p["right"]) != (case["left"], case["right"]) or p["n"] != 18:
                raise ValueError(j)
            x = poses(panel["monomers"], case)
            names = None
            labels = None
        else:
            k = p["block"]
            desc = blocks[k]
            file = a.cache / str(i) / f"{k}.npz"
            if (
                p["archive"] != i
                or p["single"]
                or desc["block"] != k
                or desc["pair"] != p["left"] + "_" + p["right"]
                or desc["n"] != p["n"]
                or digest(file) != desc["sha256"]
            ):
                raise ValueError((i, k))
            with np.load(file) as f:
                x = f["coords"]
                names = f["names"]
                labels = f["meta"]
            np.testing.assert_array_equal(
                labels[:, :3], np.stack([old[b][sl] for b in ("index", "kind", "reference")], 1)
            )
        if not (old["pair"][sl] == j).all() or len(x) != p["n"]:
            raise ValueError((i, j))
        yield sl, p, x, names, labels
        start = stop
    if start != len(old):
        raise ValueError("Missing coordinates")


def part(arg):
    a, i = arg
    since = time.monotonic()
    data, info = prior(a.earlier / "analysis", i)
    template = load(a.base / "templates.json", TEMPLATES)["monomers"]
    audit = load(a.base / "audit.json", AUDIT)
    file = f"archive-{i}.json"
    archive = load(a.base / "audit" / file, audit["files"][file])
    path = (a.source if i < 5 else a.base / "source") / archive["name"]
    if archive["source"] != digest(path):
        raise ValueError(path)
    arr = np.full((len(data), 4, 5), np.nan)
    it = geometries(a, i, info["pairs"], data)
    filled = 0
    checked = 0
    matched = load(a.matched / "source/components.json", MATCHED)
    for k, (name, kind, fn, raw, label) in enumerate(records(path, Counter())):
        if filled == len(data) or k != data["index"][filled]:
            continue
        if not filled or data["pair"][filled] != data["pair"][filled - 1]:
            sl, p, x, names, labels = next(it)
            if sl.start != filled:
                raise ValueError(k)
            ma = template["prot"][p["left"]]
            mb = template["lig"][p["right"]]
            symbols = ma["symbols"] + mb["symbols"]
        idx = filled - sl.start
        if (
            name != p["left"] + "_" + p["right"]
            or label != "dimerpairs"
            or fn != names[idx].decode()
            or KINDS.index(kind) != data["kind"][filled]
        ):
            raise ValueError(k)
        q, z, xyz, aug, jun, _ = fields(fn, raw)
        if (
            q != (ma["net"], mb["net"], len(ma["z"]))
            or [s.decode() for s in z] != symbols
            or (aug, jun) != tuple(labels[idx, 2:])
        ):
            raise ValueError(k)
        if not np.array_equal(x[idx].ravel(), xyz):
            raise ValueError(k)
        alt = raw.splitlines()[1].split(b",")[4:24]
        vec = np.array(alt, dtype="f8")
        if i == 3 and str(p["block"]) in matched["blocks"]:
            np.testing.assert_array_equal(vec, matched["blocks"][str(p["block"])][idx])
            checked += 1
        arr[filled] = vec.reshape(4, 5)
        filled += 1
    if (
        next(it, None) is not None
        or filled != len(data)
        or not np.isfinite(arr).all()
        or k + 1 != archive["total"]
        or checked != (440 if i == 3 else 0)
    ):
        raise ValueError((i, filled, checked))
    np.testing.assert_array_equal(arr[:, 2, 1], data["reference"])
    gap = float(np.max(abs(arr[:, :, 0] - arr[:, :, 1:].sum(2)), initial=0))
    if gap > 1e-7:
        raise ValueError(gap)
    file = a.root / f"components/{i}.npy"
    np.save(file, arr)
    result = dict(
        origin=archive["source"],
        index=i,
        rows=filled,
        pairs=len(info["pairs"]),
        parent=info["file"],
        max_sum_error=gap,
        matched=checked,
        sha256=digest(file),
    )
    print(i, filled, checked, gap, round(time.monotonic() - since, 1), flush=True)
    return result


def main(a):
    (a.root / "components").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=9) as pool:
        pieces = list(pool.map(part, [(a, i) for i in range(9)]))
    if sum(x["rows"] for x in pieces) != 1608792 or sum(x["pairs"] for x in pieces) != 8793:
        raise ValueError("Changed domain")
    save(
        dict(
            archives=pieces,
            code=digest(Path(__file__)),
            audit=AUDIT,
            columns=["total", "electrostatic", "exchange", "induction", "dispersion"],
            layout=["jun", "jun_scaled", "aug", "aug_scaled"],
        ),
        a.root / "components/index.json",
    )


if __name__ == "__main__":
    main(cli().parse_args())
