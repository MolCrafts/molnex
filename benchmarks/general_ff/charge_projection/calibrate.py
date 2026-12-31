"""Fit a small, fixed grid from training normal equations, select one shared recipe on dev."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from charge_projection import cache
from charge_projection import operators as op
from charge_projection import transfer as tf
from field_response.common import require
from nonbonded.identity import digest, read, save

CODE = "c9c17d3a6087032670bbb9cda2b5bf517c2a7cc3aa60f819addaf6919a3f4c0e"
COLUMNS = ("mean_D", "motion_D", "first_D", "other_D", "opposite", "peak_e_raw", "max_frame_D")
INDEX = {k: i for i, k in enumerate(COLUMNS)}
GRID = {f"{mode}_{reg}": (mode, reg) for mode in tf.MODES for reg in op.REGULARIZATION}


def observations(rows, design, d):
    atoms = frames = offset = 0
    for r in rows:
        n, k = len(r["z"]), r["frames"]
        a = design[atoms : atoms + n]
        atoms += n
        if cache.fitting(r):
            continue
        sl = slice(frames, frames + k)
        j = d["sens"][offset : offset + 3 * n * k].reshape(k, 3, n)
        yield op.Observation(a, j, d["neutral"][sl], d["target"][sl], d["rot"][sl])
        frames += k
        offset += 3 * n * k
    require(
        len(design) == atoms and len(d["target"]) == frames and len(d["sens"]) == offset,
        "Development offsets",
    )


def summarize(v):
    require(
        v.ndim == 2 and v.shape[1] == len(COLUMNS) and np.isfinite(v).all() and len(v) > 0,
        "Missing subgroup",
    )
    summary = {}
    for k in COLUMNS[:4]:
        y = v[:, INDEX[k]]
        summary[k] = dict(
            mean=float(y.mean()),
            p95=float(np.quantile(y, 0.95)),
            peak=float(y.max()),
            worst_five_percent=float(np.sort(y)[-math.ceil(len(y) * 0.05) :].mean()),
            above_2=int((y > 2).sum()),
        )
    return dict(
        **summary,
        n=len(v),
        opposite=int(v[:, 4].sum()),
        peak_e_raw=float(v[:, 5].max()),
        capped=int((v[:, 5] > tf.LIMIT).sum()),
        worst_frame_D=float(v[:, 6].max()),
    )


def delta(a, b):
    out = {}
    for i, k in enumerate(COLUMNS[:4]):
        y = a[:, i] - b[:, i]
        out[k] = dict(
            mean=float(y.mean()),
            improved=int((y < 0).sum()),
            better=int((y < -0.5).sum()),
            worse=int((y > 0.5).sum()),
            max_increase=float(y.max()),
            max_reduction=float(-y.min()),
        )
    return out


def risk(summary):
    return (
        0.5 * summary["mean_D"]["mean"]
        + 0.25 * summary["motion_D"]["mean"]
        + 0.25 * summary["mean_D"]["worst_five_percent"]
    )


def describe(a, prior, labels):
    total = summarize(a)
    paired = delta(a, prior)
    per = {}
    for k in op.WEIGHT:
        ids = labels == k
        per[str(k)] = dict(overall=summarize(a[ids]), change=delta(a[ids], prior[ids]))
    value = sum(op.WEIGHT[k] * risk(per[str(k)]["overall"]) for k in op.WEIGHT)
    # Only a dev-side label. Selection never uses external confirmation results.
    keep = (
        all(paired[k]["mean"] <= 0.0 for k in COLUMNS[:4])
        and paired["mean_D"]["better"] >= paired["mean_D"]["worse"]
    )
    keep = keep and all(per[str(k)]["change"]["mean_D"]["mean"] <= 0.0 for k in op.WEIGHT)
    return dict(overall=total, by_charge=per, delta=paired, risk=value, protects=bool(keep))


def choose(tables):
    base = {k: t["off"]["risk"] for k, t in tables.items()}
    options = {}
    for name, (mode, reg) in GRID.items():
        worst = max(t[name]["risk"] - base[k] for k, t in tables.items())
        options[name] = dict(
            qualifies=bool(worst < 0 and all(t[name]["protects"] for t in tables.values())),
            worst_delta=worst,
            width=len(tf.ids(mode)),
            reg=reg,
        )
    chosen = min(
        options,
        key=lambda k: (
            not options[k]["qualifies"],
            options[k]["worst_delta"],
            options[k]["width"],
            k,
        ),
    )
    return chosen, options


def evaluate(root, rows, token, key):
    path = root / "cache" / key
    arr = path.with_suffix(".npz")
    mat = path.with_suffix(".npy")
    require(token["arrays"] == digest(arr) and token["design"] == digest(mat), "Wrong matrices")
    with np.load(arr, allow_pickle=False) as f:
        d = dict(f)
    x = np.load(mat, mmap_mode="r", allow_pickle=False)
    require(
        x.shape == (token["atoms"], tf.SIZE)
        and len(d["target"]) == sum(r["frames"] for r in rows if not cache.fitting(r)),
        "Cache lengths",
    )
    gram = d["gram"]
    params = {"off": np.zeros(tf.SIZE)}
    diagnostics = {}
    for k, args in GRID.items():
        params[k], diagnostics[k] = op.solve(gram, *args)
    coeff = np.column_stack(list(params.values()))
    v = np.stack([op.score(r, coeff) for r in observations(rows, x, d)])
    labels = np.array([r["net"] for r in rows if not cache.fitting(r)])
    require(
        len(v) == token["dev"] == len(labels) and abs(v[:, 0, 5]).max() == 0, "Unexpected dev cases"
    )
    summaries = {k: describe(v[:, j], v[:, 0], labels) for j, k in enumerate(params)}
    return v, params, diagnostics, summaries


def run(root, token):
    h = read(root / "records/cache.json", token)
    require(
        h["program"] == CODE == digest(cache.__file__)
        and h["data"] == cache.DATA
        and h["pilot"] == cache.PILOT,
        "Unverified cache",
    )
    rows, _ = cache.data(root)
    dev = np.array([not cache.fitting(r) for r in rows])
    labels = np.array([r["net"] for r in rows])
    require(
        Counter(labels[dev].tolist()) == Counter({-1: 19, 1: 67, 0: 1265})
        and Counter(labels[~dev].tolist()) == Counter({-1: 116, 1: 307, 0: 9098}),
        "Coverage",
    )
    scores = {}
    values = {}
    weights = {}
    diagnostics = {}
    for k in tf.BASES:
        values[k], weights[k], diagnostics[k], scores[k] = evaluate(root, rows, h["arrays"][k], k)
    choice, criteria = choose(scores)
    detail = {}
    payload = {"net": labels[dev]}
    for k in tf.BASES:
        q = weights[k][choice]
        raw = np.load(root / "cache" / (k + ".npy"), mmap_mode="r", allow_pickle=False) @ q
        offset = 0
        fit_peaks = []
        for r in rows:
            n = len(r["z"])
            if cache.fitting(r):
                fit_peaks.append(float(abs(raw[offset : offset + n]).max()))
            offset += n
        peak = np.array(fit_peaks)
        detail[k] = dict(
            train_peak=float(peak.max()),
            train_capped=int((peak > tf.LIMIT).sum()),
            training=len(peak),
            dev=scores[k][choice]["overall"]["n"],
        )
        payload[k] = values[k]
        for mode, coef in weights[k].items():
            payload[k + "." + mode] = coef
        for mode in ("off", choice):
            s = scores[k][mode]
            print(
                k,
                mode,
                s["risk"],
                s["overall"]["mean_D"],
                s["overall"]["motion_D"]["mean"],
                s["overall"]["capped"],
            )
    path = root / "records/readouts.npz"
    require(not path.exists(), "Readouts already frozen")
    np.savez(path, **payload)
    print(choice, criteria[choice])
    print(
        save(
            path.with_suffix(".json"),
            dict(
                cache=token,
                program=digest(__file__),
                spec=h["spec"],
                arrays=digest(path),
                choice=choice,
                methods=["off", *GRID],
                columns=COLUMNS,
                criteria=criteria,
                dev=scores,
                profiles=detail,
                solves=diagnostics,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("token")
    a = p.parse_args()
    run(a.root, a.token)
