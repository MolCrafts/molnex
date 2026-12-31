"""Count the exact THREE motif on the model's training and independent panels."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

import axes
from field_response import common as c
from production.quantum import PANELS
from recorded_sources import sources_for

MANIFEST = "a50acbf8fd4f342d8ad5f4548478eaa65603924d089f71c72f7763d334638f6b"
PLAN = "569183ae48a2b1ce13c861758dfaa6082108dd4e5141b0ec18d98a9d68ea7cc4"
FIELDS = "n e net held train z equivalent pairs node x frame_mask".split()


def pick(z, eq, pairs):
    """For exactly three neighbors the variance of (element, class) must vanish."""
    i, j = pairs.T
    idx = np.concatenate([i, j])
    value = z * 128 + eq
    c.require(
        z.min() > 0 and z.max() <= 118 and eq.min() >= 0 and eq.max() < 128, "Class encoding"
    )
    v = np.concatenate([value[j], value[i]])
    n = len(z)
    degree = np.bincount(idx, minlength=n)
    s = np.bincount(idx, weights=v, minlength=n)
    t = np.bincount(idx, weights=v * v, minlength=n)
    return np.flatnonzero((degree == 3) & (s * s == 3 * t))


def classify(z, eq, pairs, nodes, x, net, masks=None):
    recipe = axes.recipes(z, pairs, eq, nodes)
    hits = np.flatnonzero(np.isin(recipe[:, 0], (axes.THREE, axes.NORMAL)))
    np.testing.assert_array_equal(hits, pick(z, eq, pairs))
    data = []
    for i in hits:
        kind, *ref = recipe[i]
        n, center = mp.op.pyramidal_geometry(np.asarray(x[ref] - x[i], dtype=float), min_length=0.0)
        area = float(mp.op.vector_lengths(n))
        live = (area if kind == axes.NORMAL else float(mp.op.vector_lengths(3 * center))) > 1e-6
        if masks is not None:
            c.require(
                masks[i, 2] == live and masks[i, 1] == (live and kind == axes.THREE),
                "Live mask mismatch",
            )
        h = float(abs(center @ n) / area) if area > 1e-6 else None
        data.append(
            dict(
                mode="THREE" if kind == axes.THREE else "NORMAL",
                pair=f"{z[i]}-{z[ref[0]]}",
                net=int(net),
                height=h,
                live=bool(live),
            )
        )
    return data


def summary(n, graphs):
    all_sites = [site for g in graphs for site in g]
    result = dict(rows=n, sites=len(all_sites))
    for key in ["THREE", "NORMAL"]:
        rows = [s for s in all_sites if s["mode"] == key]
        h = np.array([s["height"] for s in rows if s["height"] is not None])
        result[key] = dict(
            sites=len(rows),
            graphs=sum(any(s["mode"] == key for s in g) for g in graphs),
            pairs=dict(Counter(s["pair"] for s in rows)),
            neutral_pairs=dict(Counter(s["pair"] for s in rows if s["net"] == 0)),
            singular=sum(not s["live"] for s in rows),
            degenerate=len(rows) - len(h),
            near=int((h <= 0.025).sum()),
            varying=int((h < 1 / 3).sum()),
            abs_h=np.quantile(h, [0, 0.25, 0.5, 0.75, 1]).tolist() if len(h) else [],
        )
    return result


def public(root):
    out = {}
    for name, token in PANELS.items():
        records = c.read(root / name / "panel.json", token)["records"]
        entries = []
        for r in records:
            g = r["graph"]
            entries.append(
                classify(
                    np.array(r["z"]),
                    np.array(g["equivalent"]),
                    np.array(g["pairs"], dtype=np.int64).reshape(-1, 2),
                    np.array(g["node"]),
                    np.array(r["x"], float),
                    r["net"],
                )
            )
        out[name] = summary(len(records), entries)
    return out


def load(folder):
    m = c.read(folder / "manifest.json", MANIFEST)
    original = sources_for(folder / "manifest.json")
    c.require(original(axes.__file__) == m["source_code"]["axes.py"], "Changed training code")
    d = {}
    for key in FIELDS:
        p = folder / (key + ".bin")
        schema = m["fields"][key]
        c.require(
            p.stat().st_size == schema["bytes"] and c.digest(p) == schema["sha256"],
            "Modified " + key,
        )
        d[key] = np.memmap(p, dtype=schema["dtype"], mode="r", shape=tuple(schema["shape"]))
    return d


def census(folder):
    d = load(folder)
    n, e = d["n"][:-1], d["e"][:-1]
    c.require(
        len(n) == 2453170
        and n.min() >= 1
        and n.max() <= 70
        and e.min() >= 0
        and n.sum() == len(d["z"]) - 1
        and e.sum() == len(d["pairs"]) - 1,
        "Wrong sentinel",
    )
    u = np.r_[0, n.cumsum()]
    v = np.r_[0, e.cumsum()]
    state = np.zeros(len(n), np.int8)
    for tag, ix in enumerate(["train", "held"], 1):
        c.require(
            d[ix].max() < len(n) and d[ix].min() >= 0 and (state[d[ix]] == 0).all(),
            "Invalid graph id",
        )
        state[d[ix]] = tag
    c.require(
        state.min() == 1 and len(d["train"]) + len(d["held"]) == len(n), "Incomplete partition"
    )
    group = {1: [], 2: []}
    verify = np.random.default_rng(122349)
    negatives = 0
    for a in range(0, len(n), 8192):
        b = min(a + 8192, len(n))
        i = slice(u[a], u[b])
        p = d["pairs"][v[a] : v[b]]
        cap = np.repeat(n[a:b], e[a:b])
        c.require(p.min() >= 0 and (p < cap[:, None]).all(), "Nonlocal edge")
        pairs = p + np.repeat(u[a:b] - u[a], e[a:b])[:, None]
        candidates = pick(d["z"][i], d["equivalent"][i], pairs)
        ids = np.unique(np.searchsorted(u[a : b + 1], u[a] + candidates, side="right") - 1) + a
        check = verify.choice(
            np.setdiff1d(np.arange(a, b), ids), min(3, b - a - len(ids)), replace=False
        )
        negatives += len(check)
        count = 0
        for j in np.r_[ids, check]:
            loc = slice(u[j], u[j + 1])
            r = classify(
                d["z"][loc],
                d["equivalent"][loc],
                d["pairs"][v[j] : v[j + 1]],
                d["node"][loc],
                d["x"][loc],
                d["net"][j],
                d["frame_mask"][loc],
            )
            if r:
                c.require(j in ids, "False negative")
                group[state[j]].append(r)
                count += len(r)
            else:
                c.require(j in check, "False positive")
        c.require(count == len(candidates), "Missed a site")
        if a % 409600 == 0:
            print("processed", b, len(group[1]), len(group[2]))
    return dict(
        train=summary(len(d["train"]), group[1]),
        monitor=summary(len(d["held"]), group[2]),
        negatives=negatives,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "resident", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    c.require(c.digest(Path(__file__).with_name("COVERAGE.md")) == PLAN, "Missing scope")
    panels = public(a.study)
    print(panels)
    cohorts = census(a.resident)
    print(cohorts)
    print(
        c.save(
            a.dest,
            dict(
                program=c.digest(__file__),
                scope=PLAN,
                source=MANIFEST,
                panels=PANELS,
                trained=False,
                **panels,
                **cohorts,
            ),
        )
    )
