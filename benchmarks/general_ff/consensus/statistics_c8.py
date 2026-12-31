"""NumPy-only paired analysis for graph-based multiconformer parameterizations."""

from __future__ import annotations

from collections import Counter

import numpy as np

MODELS = ("b7s", "b8m", "single", "first", "mean8", "c8")
PAIRS = (
    ("c8", "b8m"),
    ("c8", "b7s"),
    ("c8", "single"),
    ("c8", "mean8"),
    ("c8", "first"),
    ("first", "b8m"),
    ("mean8", "b8m"),
    ("single", "b8m"),
)
SIZES = {"09": 48, "10": 96, "primary": 432, "small": 48, "large": 48}


def distribution(a):
    return dict(
        mean=a.mean(0).tolist(),
        median=np.median(a, axis=0).tolist(),
        p90=np.quantile(a, 0.90, axis=0).tolist(),
        maximum=a.max(0).tolist(),
    )


def difference(x, y):
    delta = (x - y)[:, :2]
    b = np.empty((4096, 2))
    rng = np.random.default_rng(137)
    for i in range(0, 4096, 128):
        idx = rng.integers(len(x), size=(128, len(x)))
        b[i : i + 128] = delta[idx].mean(1)
    ci = np.quantile(b, [0.025, 0.975], axis=0)
    return dict(
        mean=delta.mean(0).tolist(),
        lower=ci[0].tolist(),
        upper=ci[1].tolist(),
        both=bool(max(ci[1]) < 0),
        improved=(delta < 0).mean(0).tolist(),
        both_better=float((delta < 0).all(1).mean()),
        replicates=len(b),
    )


def summarize(records, subset):
    if not records or len(set(r["group"] for r in records)) != len(records):
        raise ValueError("Expected one observation per scaffold")
    data = sorted(records, key=lambda r: r["group"])
    scores = {}
    for m in MODELS:
        a = np.array([r["base"]["scores"][m] for r in data])
        if subset != "base":
            b = np.array([r["alt"]["scores"][m] for r in data])
            if subset == "average":
                a = (a + b) / 2
            elif subset == "alt":
                a = b
            else:
                raise ValueError("Unexpected frame")
        if a.shape != (len(records), 5) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("Invalid scores")
        scores[m] = a
    return dict(
        count=len(data),
        fallback=sum(r["fallback"] for r in data),
        metrics={m: distribution(a) for m, a in scores.items()},
        paired={x + "-minus-" + y: difference(scores[x], scores[y]) for x, y in PAIRS},
    )


def tabulate(records, scope):
    if scope not in ("dual", "primary", "all"):
        raise ValueError("Invalid scope")
    use = {"09", "10"} if scope == "dual" else {"primary"} if scope == "primary" else set(SIZES)
    if Counter(r["subset"] for r in records) != {k: SIZES[k] for k in use} or len(
        set(r["group"] for r in records)
    ) != len(records):
        raise ValueError("Incorrect scaffold selection")
    groups = {}
    for k in ("09", "10", "pooled"):
        if scope == "primary":
            continue
        rows = [r for r in records if r["subset"] in (("09", "10") if k == "pooled" else (k,))]
        for frame in ("base", "alt", "average"):
            groups[k + "/" + frame] = summarize(rows, frame)
        for frame in ("base", "alt"):
            close = [
                r for r in rows if r[frame]["nearest"] is not None and r[frame]["nearest"] < 0.1
            ]
            far = [
                r for r in rows if r[frame]["nearest"] is not None and r[frame]["nearest"] >= 0.1
            ]
            if close:
                groups[k + "/" + frame + "/near"] = summarize(close, frame)
            if far:
                groups[k + "/" + frame + "/distinct"] = summarize(far, frame)
    for k in ("primary", "small", "large"):
        if k not in use:
            continue
        rows = [r for r in records if r["subset"] == k]
        groups[k] = summarize(rows, "base")
        supported = [r for r in rows if not r["fallback"]]
        if supported:
            groups[k + "/supported"] = summarize(supported, "base")
        for q in (-1, 0, 1):
            selected = [r for r in rows if r["net"] == q]
            if len(selected) != len(rows) // 3:
                raise ValueError("Imbalanced panel")
            groups[f"{k}/q={q}"] = summarize(selected, "base")
        for label, mask in (("near", True), ("distinct", False)):
            selected = [r for r in supported if (r["base"]["nearest"] < 0.1) == mask]
            if selected:
                groups[k + "/" + label] = summarize(selected, "base")
    targets = ["primary", "pooled/alt", "pooled/average"]
    verdict = {k: groups[k]["paired"]["c8-minus-b8m"]["both"] for k in targets if k in groups}
    return dict(
        groups=groups, gates=verdict, passed=all(verdict.values()) if len(verdict) == 3 else None
    )
