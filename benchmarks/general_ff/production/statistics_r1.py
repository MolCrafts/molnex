"""NumPy-only reaggregation. The resampling unit is always one distinct scaffold."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

COLUMNS = ("esp_1.6", "dipole_D", "esp_1.0", "esp_1.2", "esp_2.0")
REGISTERED = (("r1", "b8m"), ("r1_full", "b8m_full"))
SECONDARY = (("r1", "b7s"), ("r1_full", "b5all_full"))
EXTRA = (
    ("r1_direct", "b8m_direct"),
    ("r1_cloud", "b8m_cloud"),
    ("r1", "r1_direct"),
    ("r1_full", "r1_cloud"),
    ("b8m", "b7s"),
    ("b8m_full", "b5all_full"),
)
METHODS = tuple(
    sorted({k for a in REGISTERED + SECONDARY + EXTRA for k in a} | {"b5all_direct", "b5all_cloud"})
)
SIZES = {
    "independent": 1152,
    "second": 288,
    "18_primary": 576,
    "18_stress": 160,
    "10_legacy": 288,
    "10_alternate": 96,
    "13_challenge": 160,
    "19_primary": 432,
    "19_small": 48,
    "19_large": 48,
}
REPLICATES = 4096
SEED = 137


def bootstrap(deltas, groups):
    """Return mean-difference quantiles for all columns under identical draws."""
    a = np.asarray(deltas, dtype=float)
    n = len(groups)
    if (
        n < 1
        or a.shape[0] != n
        or a.ndim != 2
        or not a.shape[1]
        or len(set(groups)) != n
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected one finite vector per unique scaffold")
    a = a[np.argsort(groups)]
    rng = np.random.default_rng(SEED)
    batches = []
    for _ in range(REPLICATES // 64):
        ids = rng.integers(0, n, (64, n))
        batches.append(a[ids].mean(1))
    return np.quantile(np.concatenate(batches), [0.025, 0.975], axis=0)


def decide(upper):
    values = np.asarray(upper)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("Expected two finite upper limits")
    return dict(esp=bool(values[0] < 0), dipole=bool(values[1] < 0), both=bool(values.max() < 0))


def aggregate(rows, *, detail=True):
    if not rows or any(set(r["scores"]) != set(METHODS) for r in rows):
        raise ValueError("Empty sample or missing method")
    rows = sorted(rows, key=lambda r: r["group"])
    groups = [r["group"] for r in rows]
    arrays = {k: np.asarray([r["scores"][k] for r in rows], dtype=float) for k in METHODS}
    if any(
        a.shape != (len(rows), len(COLUMNS)) or not np.isfinite(a).all() or (a < 0).any()
        for a in arrays.values()
    ):
        raise ValueError("Invalid metric vector")
    metrics = {
        k: dict(
            mean=a.mean(0).tolist(),
            median=np.median(a, axis=0).tolist(),
            p90=np.quantile(a, 0.90, axis=0).tolist(),
            maximum=a.max(0).tolist(),
            worst=[rows[int(np.argmax(a[:, j]))]["uid"] for j in range(2)],
        )
        for k, a in arrays.items()
    }
    pairs = REGISTERED + SECONDARY + (EXTRA if detail else ())
    values = [(arrays[a] - arrays[b])[:, :2] for a, b in pairs]
    ci = bootstrap(np.column_stack(values), groups).reshape(2, len(pairs), 2)
    comparisons = {}
    for j, ((a, b), delta) in enumerate(zip(pairs, values, strict=True)):
        comparisons[f"{a}-minus-{b}"] = dict(
            mean=delta.mean(0).tolist(),
            lower=ci[0, j].tolist(),
            upper=ci[1, j].tolist(),
            better=(delta < 0).mean(0).tolist(),
            both_better=float((delta < 0).all(1).mean()),
            replicates=REPLICATES,
            **decide(ci[1, j]),
        )
    return dict(count=len(rows), metrics=metrics, paired=comparisons)


def paired_poses(primary, second):
    first = {r["uid"]: r for r in primary}
    matched = []
    average = []
    if len(first) != len(primary) or len({r["uid"] for r in second}) != len(second):
        raise ValueError("Duplicate poses")
    for r in second:
        if r["uid"] not in first:
            raise ValueError("No earlier pose")
        ref = first[r["uid"]]
        if any(r[k] != ref[k] for k in ("group", "net", "n", "band")):
            raise ValueError("Pose graph mismatch")
        values = {
            k: ((np.asarray(ref["scores"][k]) + np.asarray(r["scores"][k])) * 0.5).tolist()
            for k in METHODS
        }
        matched.append(ref)
        average.append(dict(ref, scores=values))
    return matched, average


def partitions(rows):
    result = defaultdict(list)
    if len({r["key"] for r in rows}) != len(rows) or Counter(r["subset"] for r in rows) != SIZES:
        raise ValueError("Unexpected frame inventory")
    for r in rows:
        result[r["subset"]].append(r)
    original = [r for r in rows if r["subset"] not in ("second", "10_alternate")]
    if len({r["group"] for r in original}) != len(original) or len(
        {r["uid"] for r in original}
    ) != len(original):
        raise ValueError("Scaffold reused between samples")
    for name, count in (("independent", 384), ("second", 96)):
        if Counter(r["net"] for r in result[name]) != {q: count for q in (-1, 0, 1)}:
            raise ValueError("Charge imbalance in registered sample")
    result["matched_source"], result["two_frame_mean"] = paired_poses(
        result["independent"], result["second"]
    )
    paired_poses(result["10_legacy"], result["10_alternate"])
    for name in ("independent", "second", "matched_source", "two_frame_mean"):
        for r in result[name]:
            result[f"{name}/q={r['net']}"].append(r)
            if name in ("independent", "second"):
                if type(r["positive_homo"]) is not bool:
                    raise ValueError("Missing HOMO diagnostic")
                bucket = "positive" if r["positive_homo"] else "nonpositive"
                result[f"{name}/homo={bucket}"].append(r)
    return dict(result)


def summarize(rows):
    groups = {
        name: aggregate(items, detail="/" not in name) for name, items in partitions(rows).items()
    }
    decisions = {
        name: {
            f"{a}-minus-{b}": groups[name]["paired"][f"{a}-minus-{b}"]["both"]
            for a, b in REGISTERED + SECONDARY
        }
        for name in ("independent", "matched_source", "second", "two_frame_mean")
    }
    return dict(
        columns=list(COLUMNS),
        count=len(rows),
        unique_graphs=len({r["uid"] for r in rows}),
        seed=SEED,
        replicates=REPLICATES,
        groups=groups,
        decisions=decisions,
    )


def transfer_shift(rows):
    """Exploratory paired change in errors when a fixed table is applied to a second pose."""
    sources, destinations = [], []
    for item in rows:
        if item["subset"] == "independent":
            sources.append(item)
        if item["subset"] == "second":
            destinations.append(item)
    origins, _ = paired_poses(sources, destinations)
    groups = [r["group"] for r in origins]
    result = {}
    for a, b in REGISTERED:

        def gap(items):
            return np.array([np.subtract(r["scores"][a][:2], r["scores"][b][:2]) for r in items])

        shift = gap(destinations) - gap(origins)
        ci = bootstrap(shift, groups)
        result[f"{a}-minus-{b}"] = dict(
            count=len(groups),
            mean=shift.mean(0).tolist(),
            lower=ci[0].tolist(),
            upper=ci[1].tolist(),
            fraction_positive=(shift > 0).mean(0).tolist(),
        )
    return result
