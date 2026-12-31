"""Pair-level preregistered results and sensitivity checks, no clipping or outcome filters."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from nonbonded.sealed import LOCK, require
from nonbonded.sources import inventory

INPUTS = {
    "des": "800e590aa8b585aec233199e18e8ab6234638a83bf2f3050f2539d8a69fa3fb9",
    "fig": "2c6f9f66829ea881882afde2787918cc4131d5c1e73f3e2e11d93fdfeea58686",
}
MODELS = (
    "gaff",
    "gaff_point",
    "induction_only",
    "static",
    "static_plus",
    "mutual",
    "mutual_off",
    "static_point",
    "ff_total",
    "pol_total",
)
CONTRASTS = (
    ("static", "gaff"),
    ("mutual", "gaff"),
    ("mutual", "static"),
    ("static_plus", "static"),
    ("mutual_off", "mutual"),
    ("static_point", "static"),
    ("static", "ff_total"),
    ("mutual", "ff_total"),
    ("static", "pol_total"),
    ("mutual", "pol_total"),
)
DRAWS = 4096
SEED = 137


def load_set(root, name):
    require(root)
    folder = root / "evaluation"
    m = read(folder / (name + ".json"), INPUTS[name])
    file = folder / (name + ".npz")
    if digest(file) != m["file"] or m["lock"] != LOCK:
        raise ValueError(name)
    with np.load(file) as f:
        data = {k: f[k] for k in f.files}
    labels, data["pid"] = np.unique(data.pop("pair"), return_inverse=True)
    cfg, _ = inventory(root)
    used = set(read(root / "cache/fitting.json")["records"])
    fit = used & {v["pair"] for v in cfg["rosters"]["des"] if v["split"] == "fit"}
    dev = used & {v["pair"] for v in cfg["rosters"]["des"] if v["split"] == "dev"}
    if (len(fit), len(dev), len(used)) != (2004, 240, 2244) or fit & dev:
        raise ValueError("Different development counts")
    if set(labels) & used:
        raise ValueError("Contaminated pairs")
    seen = {v for k in fit for v in cfg["labels"][k].split("\n")}
    num = np.asarray([len(set(cfg["labels"][k].split("\n")) - seen) for k in labels])
    data["novel"] = num[data["pid"]]
    return data


def pair_columns(y, labels):
    count = np.bincount(labels)
    use = count > 0
    n = count[use]
    mae = np.bincount(labels, abs(y))[use] / n
    rmse = np.sqrt(np.bincount(labels, y * y)[use] / n)
    bias = np.bincount(labels, y)[use] / n
    return np.stack((mae, rmse, bias), 1)


def describe(r, pairs):
    u = np.abs(r)
    q = np.percentile(u, [50, 90, 95, 99])
    worst = math.ceil(len(u) * 0.01)
    return dict(
        pair_mae=float(pairs[:, 0].mean()),
        mean_pair_rmse=float(pairs[:, 1].mean()),
        pair_bias=float(pairs[:, 2].mean()),
        pooled_mae=float(u.mean()),
        pooled_rmse=float(np.sqrt((u * u).mean())),
        pooled_bias=float(r.mean()),
        p50=float(q[0]),
        p90=float(q[1]),
        p95=float(q[2]),
        p99=float(q[3]),
        maximum=float(u.max()),
        share_top1=float(np.partition(u, -worst)[-worst:].sum() / u.sum()) if u.sum() else 0.0,
    )


def compare(metrics, allow):
    contrasts = [(k, l) for k, l in CONTRASTS if k in metrics and l in metrics]
    names = [k + "-" + l for k, l in contrasts]
    if not contrasts:
        return {}
    d = np.stack([(metrics[k] - metrics[l])[:, :2] for k, l in contrasts], 1)
    u = d.mean(0)
    better = (d < 0).mean(0)
    report = {
        name: dict(delta=u[j].tolist(), better=better[j].tolist()) for j, name in enumerate(names)
    }
    if allow:
        rng = np.random.default_rng(SEED)
        out = []
        for _ in range(DRAWS // 32):
            ids = rng.integers(0, len(d), size=(32, len(d)))
            out.append(d[ids].mean(1))
        lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5], axis=0)
        for j, name in enumerate(names):
            report[name].update(
                lower=lo[j].tolist(), upper=hi[j].tolist(), both=bool((hi[j] < 0).all())
            )
    return report


def measure(data, m, *, bootstrap=False, names=MODELS):
    y = data["total"][m]
    ids = data["pid"][m]
    if not len(ids):
        return None
    rows = {}
    metrics = {}
    for k in names:
        if k not in data:
            continue
        values = data[k][m]
        if not np.isfinite(values).all():
            continue
        r = values - y
        rows[k] = pair_columns(r, ids)
        metrics[k] = describe(r, rows[k])
    n = len(np.unique(ids))
    return dict(rows=len(y), pairs=n, metrics=metrics, paired=compare(rows, bootstrap and n >= 2))


def panel(d):
    all_rows = d["good"] & ~d["mono"]
    c = all_rows & np.isfinite(d["pol_total"])
    masks = dict(
        primary=all_rows,
        common=c,
        with_single=d["good"],
        single=d["good"] & d["mono"],
        official=np.isfinite(d["pol_total"]),
        neutral=c & (d["ions"] == 0),
        ion=c & (d["ions"] > 0),
        one_ion=c & (d["ions"] == 1),
        opposite=c & (d["product"] < 0),
        like=c & (d["product"] > 0),
        ge2=c & (d["nearest"] >= 2.0),
        lt2=c & (d["nearest"] < 2.0),
        le0=c & (d["total"] <= 0),
        gt0=c & (d["total"] > 0),
        seen=c & (d["novel"] == 0),
        novel=c & (d["novel"] > 0),
        both_novel=c & (d["novel"] == 2),
    )
    if "source" in d:
        for j, k in enumerate(("qm_opt_dimer", "md_dimer", "md_nmer", "md_solvation")):
            masks[k] = c & (d["source"] == j)
    res = {
        k: measure(
            d, m, bootstrap=k in ("primary", "common", "lt2", "ge2", "neutral", "ion", "novel")
        )
        for k, m in masks.items()
        if m.any()
    }
    ids, starts = np.unique(d["pid"][all_rows], return_index=True)
    res["counts"] = dict(
        rows=len(d["good"]),
        records=len(np.unique(d["record"])),
        pairs=len(np.unique(d["pid"])),
        unavailable=int((~d["good"]).sum()),
        primary_novel=int(np.count_nonzero(d["novel"][all_rows][starts])),
        primary_pairs=len(ids),
    )
    return res


def original(root, data):
    arr = np.load(root / "external/direct.npy")
    np.testing.assert_array_equal(arr[:, 0], data["total"])
    delta = arr[:, 1] - data["pol_total"]
    rmse = float(np.sqrt((delta * delta).mean()))
    if not np.isfinite(delta).all() or rmse > 1.0e-3:
        raise ValueError(("Comparator mismatch", rmse))
    err = arr[:, 1] - arr[:, 0]
    return dict(
        rows=len(delta),
        raw=digest(root / "external/direct.npy"),
        mean_absolute_difference=float(abs(delta).mean()),
        maximum_difference=float(abs(delta).max()),
        rms_difference=rmse,
        official=describe(err, pair_columns(err, data["pid"])),
    )


def main(a):
    d = load_set(a.root, a.name)
    result = panel(d)
    record = dict(
        source=INPUTS[a.name],
        program=digest(Path(__file__)),
        groups=result,
        columns=["pair_mae", "mean_pair_rmse"],
        draws=DRAWS,
        seed=SEED,
    )
    if a.direct:
        if a.name != "fig":
            raise ValueError(a.name)
        record["direct"] = original(a.root, d)
    print(save(a.root / "evaluation" / (a.name + "-results.json"), record))
    for k in ("primary", "common", "ge2", "lt2", "ion", "novel"):
        group = result.get(k)
        if group:
            print(
                k,
                group["rows"],
                group["pairs"],
                {
                    m: round(t["pair_mae"], 4)
                    for m, t in group["metrics"].items()
                    if m in ("gaff", "static", "mutual", "ff_total", "pol_total")
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=["des", "fig"])
    p.add_argument("--direct", action="store_true")
    main(p.parse_args())
