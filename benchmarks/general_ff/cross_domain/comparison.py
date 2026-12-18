"""Combined common-domain and coverage reporting for the 26A frozen readouts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from compare.contact_stats import intervals, subsets
from compare.precision_results import attribution, boot_mean
from cross_domain.frames import EXTERNAL, RESERVE, roster
from cross_domain.freeze import OUT, require
from cross_domain.rescore import reference
from nonbonded.identity import digest, read, save
from nonbonded.results import describe, pair_columns
from nonbonded.sources import inventory

OUTPUTS = {
    "fig": "36455c8d03a5fe630bacc10f8acbe42bc2a8832dbefb15e369c898376c2c3ea7",
    "des": "696e5910baf2549e6788c6042dd436b30caa30cf7e22f677b81c56da7c2e29c6",
    "splinter": "5ac5103c169b1dbefd2c7043b3fbc6a92d966be11297353f8fce6160ae1c957e",
    "atlas": "0044fa299bc6315534c22abccf7bbec6fe2415091ae79e6e359fdcb02f5eedbc",
    "atlas-official": "b92df99e742091ff516c7e5e5df9e4eecfaef3862f200a5eab79ca6ccd5d67d8",
}
METHODS = ("old_static", "static", "old_mutual", "mutual", "ff_total", "pol_total")
TESTS = (
    ("mutual", "old_mutual"),
    ("static", "old_static"),
    ("mutual", "static"),
    ("mutual", "pol_total"),
    ("static", "pol_total"),
    ("old_mutual", "pol_total"),
    ("mutual", "ff_total"),
    ("static", "ff_total"),
)


def load(root, name):
    path = root / "evaluation" / f"{name}.npz"
    meta = read(path.with_suffix(".json"), OUTPUTS[name])
    if name == "atlas-official":
        if (
            meta["reserve"] != RESERVE
            or meta["tables"] != EXTERNAL
            or digest(path) != meta["arrays"]
        ):
            raise ValueError("Changed official model")
    elif digest(path) != meta["file"] or meta["release"] != OUT:
        raise ValueError("Changed scores")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def summarize(d, mask, bootstrap, desc=None, methods=METHODS, tests=TESTS):
    y = d["total"][mask]
    ids = d["pid"][mask]
    if not len(y):
        return None
    if not np.isfinite(y).all():
        raise ValueError("Invalid labels")
    retained = np.unique(ids)
    metrics = {}
    columns = {}
    for k in methods:
        values = d[k][mask]
        if np.isfinite(values).all():
            diff = values - y
            columns[k] = pair_columns(diff, ids)
            metrics[k] = describe(diff, columns[k])
    pairs = [(l, r) for l, r in tests if l in metrics and r in metrics]
    if not pairs:
        return dict(rows=len(y), pairs=len(retained), metrics=metrics, paired={})
    diffs = np.stack([columns[l][:, :2] - columns[r][:, :2] for l, r in pairs], axis=1)
    result = {}
    draws = {}
    if bootstrap and len(retained) > 1:
        templates = (
            [desc[p] for p in retained] if desc is not None else [{"index": -1}] * len(retained)
        )
        draws = intervals(diffs.reshape(len(retained), -1), templates)
    for j, (l, r) in enumerate(pairs):
        delta = diffs[:, j]
        item = dict(delta=delta.mean(0).tolist(), better=(delta < 0).mean(0).tolist())
        for k, m in draws.items():
            lo, hi = m[:, 2 * j : 2 * j + 2]
            item[k] = dict(lower=lo.tolist(), upper=hi.tolist(), both=bool(np.all(hi < 0)))
        result[l + "-" + r] = item
    return dict(rows=len(y), pairs=len(retained), metrics=metrics, paired=result)


def bins(d, keep):
    y = d["total"]
    return dict(
        attractive=keep & (y <= 0),
        weak=keep & (y > 0) & (y <= 10),
        repulsive=keep & (y > 10) & (y <= 100),
        above=keep & (y > 100),
        ge2=keep & (d["nearest"] >= 2),
        lt2=keep & (d["nearest"] < 2),
        neutral=keep & (d["ions"] == 0),
        ion=keep & (d["ions"] > 0),
        opposite=keep & (d["product"] < 0),
        like=keep & (d["product"] > 0),
    )


def panels(a, name):
    d, x, desc = reference(a, name)
    for k in ("static", "mutual"):
        d["old_" + k] = d[k]
    d.update(load(a.root, name))
    if name == "splinter":
        d.update(
            nearest=x["min_r"],
            ions=x["ions"],
            product=x["charge_product"],
            good=np.ones(len(d["pid"]), bool),
            mono=np.zeros(len(d["pid"]), bool),
        )
        m = subsets(x)
        primary = m["all"]
        extra = {k: m[k] for k in ("opt_raw", "random", "opt_perturb", "matched")}
    else:
        primary = d["good"] & ~d["mono"]
        extra = {"mono": d["good"] & d["mono"]}
    good = primary & np.isfinite(d["pol_total"])
    if name == "fig":
        extra["paper"] = good & (d["total"] <= 100)
    if name != "splinter":
        extra.update(familiar=good & (d["novel"] == 0), novel=good & (d["novel"] > 0))
    masks = dict(primary=primary, common=good, **bins(d, good), **extra)
    return d, masks, desc


def unique_geometry(catalog, rows, xyz):
    # Invariant signature for the sensitivity analysis only. Sorting all
    # distances also handles inversions, exchanged fragments and atom reorderings.
    seen = {}
    keep = np.ones(len(rows), bool)
    duplicate = Counter()
    free = mp.Box(mp.core.Cell.undefined())
    for i, r in enumerate(rows):
        v = np.asarray(xyz[r["start"] : r["start"] + r["atoms"]], dtype=float)
        u, w = np.triu_indices(len(v), 1)
        dist = free.distances(v[u], v[w])
        z = np.array(catalog[r["left"]]["z"] + catalog[r["right"]]["z"])
        c = 100 * np.minimum(z[u], z[w]) + np.maximum(z[u], z[w])
        signature = (r["pair"], np.sort(np.rint(dist * 1e6).astype(np.int64) + c * 10**9).tobytes())
        j = seen.setdefault(signature, i)
        if j != i:
            keep[i] = False
            duplicate[rows[j]["label"] + " / " + r["label"]] += 1
    return keep, dict(duplicate)


def atlas(a):
    res, cat, rows, raw = roster(a.root)
    d = load(a.root, "atlas")
    d.update(load(a.root, "atlas-official"))
    refs = raw["cc"]
    s, _ = inventory(a.base)
    cfg = read(a.base / "cache/fitting.json")
    train = set(cfg["records"])
    used = [p for p in s["rosters"]["des"] if p["split"] == "fit" and p["pair"] in train]
    seen = {k for p in used for k in s["labels"][p["pair"]].split("\n")}
    if len(used) != 2004 or len(seen) != 333:
        raise ValueError("Invalid train monomers")
    labels, ids = np.unique([r["pair"] for r in rows], return_inverse=True)
    group = np.array([r["label"] for r in rows])
    flag = np.array([res["splits"][v] == "independent" for v in labels])[ids]
    nov = np.array([len(set(res["labels"][v].split("\n")) - seen) for v in labels])[ids]
    elem = [set(cat[r["left"]]["z"] + cat[r["right"]]["z"]) for r in rows]
    net = np.array([[cat[r[k]]["net"] for k in ("left", "right")] for r in rows])
    common = flag & np.isfinite(d["pol_total"])
    d.update(
        total=refs,
        pid=ids,
        novel=nov,
        ions=np.count_nonzero(net, axis=1),
        product=net.prod(1),
        good=flag,
        mono=np.zeros(len(flag), bool),
    )
    uniq, duplicated = unique_geometry(cat, rows, raw["coords"])
    m = dict(primary=flag, common=common, overlap=~flag, unique=flag & uniq, **bins(d, flag))
    part = dict(
        familiar=nov == 0,
        novel=nov > 0,
        both_novel=nov == 2,
        one_novel=nov == 1,
        phosphorus=np.array([15 in v for v in elem]),
        sulfur=np.array([16 in v and 15 not in v for v in elem]),
        no_ps=np.array([not v & {15, 16} for v in elem]),
        chon=np.array([v <= {1, 6, 7, 8} for v in elem]),
    )
    part.update({k: group == k for k in sorted(set(group))})
    m.update({k: flag & v for k, v in part.items()})
    m.update({"common_" + k: common & v for k, v in part.items()})
    m.update({"common_" + k: v for k, v in bins(d, common).items()})
    if (flag.sum(), len(np.unique(ids[flag])), common.sum(), len(np.unique(ids[common]))) != (
        12219,
        1657,
        9292,
        1250,
    ):
        raise ValueError("Wrong coverage")
    return d, m, raw, duplicated


def evaluate(a, name):
    for mode in ("static", "mutual"):
        require(a.root, mode)
    extra = {}
    if name == "atlas":
        d, m, raw, dups = atlas(a)
        desc = None
        extra.update(repeated=dups, external=OUTPUTS["atlas-official"])
    else:
        d, m, desc = panels(a, name)
    results = {}
    for key, mask in m.items():
        if not mask.any():
            continue
        results[key] = summarize(
            d,
            mask,
            name != "splinter"
            or key in ("primary", "common", "ge2", "lt2", "opt_raw", "neutral", "opposite"),
            desc,
        )
        if key in ("primary", "common", "R739x5", "attractive", "paper", "opt_raw", "unique"):
            r = results[key]
            print(
                name,
                key,
                r["pairs"],
                r["rows"],
                {k: round(v["pair_mae"], 5) for k, v in r["metrics"].items()},
                r["paired"]["mutual-old_mutual"],
                flush=True,
            )
    if name == "fig":
        results["paper"]["pooled_gap"] = boot_mean(d, m["paper"])
        if round(np.abs(d["pol_total"] - d["total"])[d["total"] <= 100].mean(), 2) != 0.36:
            raise ValueError("Published MAE mismatch")
    if name == "atlas":
        dft = dict(d, total=raw["dft"])
        extra["dft"] = {
            k: summarize(dft, v & raw["dft_valid"], True)
            for k, v in m.items()
            if (v & raw["dft_valid"]).any()
            and k
            in (
                "primary",
                "common",
                "D1200",
                "D442x10",
                "HB375x10",
                "IHB100x10",
                "HB300SPXx10",
                "SH250x10",
                "R739x5",
            )
        }
    extra.update(gap=attribution(d))
    expected = results["common"]["paired"]["mutual-pol_total"]["delta"][0]
    if abs(sum(v["contribution"] for v in extra["gap"].values()) - expected) > 1e-9:
        raise ValueError("Contribution sum")
    out = dict(
        release=OUT, input=OUTPUTS[name], method=digest(Path(__file__)), results=results, **extra
    )
    print(name, save(a.root / "evaluation" / (name + "-results.json"), out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "earlier"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+", choices=("atlas", "des", "fig", "splinter"))
    a = p.parse_args()
    for name in a.names:
        evaluate(a, name)
