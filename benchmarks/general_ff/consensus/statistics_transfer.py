"""Rebuild the distinct-pose report from per-molecule errors with NumPy alone."""

from __future__ import annotations

from collections import Counter

import numpy as np

from consensus.statistics_c8 import difference, distribution

MODELS = ("b7s", "b8m", "single", "mean8", "c8", "c8a")
PAIRS = (
    ("c8a", "b8m"),
    ("c8a", "b7s"),
    ("c8a", "single"),
    ("c8a", "c8"),
    ("c8a", "mean8"),
    ("c8", "b8m"),
    ("c8", "b7s"),
    ("single", "b8m"),
    ("mean8", "b8m"),
)
PHASES = ("source", "target", "average")


def summarize(records, frame):
    if frame not in PHASES:
        raise ValueError("Unknown comparison")
    retained = sorted(records, key=lambda r: r["group"])
    if not retained or len({r["group"] for r in retained}) != len(retained):
        raise ValueError("One observation required per scaffold")
    sources = ["source", "target"] if frame == "average" else [frame]
    values = {}
    for name in MODELS:
        levels = np.array([[r[k]["scores"][name] for r in retained] for k in sources], dtype=float)
        if (
            levels.shape != (len(sources), len(retained), 5)
            or not np.isfinite(levels).all()
            or (levels < 0).any()
        ):
            raise ValueError("Invalid transfer metrics")
        values[name] = levels.mean(0)
    return dict(
        count=len(retained),
        metrics={k: distribution(v) for k, v in values.items()},
        paired={f"{a}-minus-{b}": difference(values[a], values[b]) for a, b in PAIRS},
    )


def tabulate(records):
    if len(records) != 423 or len({r["uid"] for r in records}) != len(records):
        raise ValueError("Missing or repeated source molecules")
    pairs = [r for r in records if "target" in r]
    if Counter(r["net"] for r in pairs) != {-1: 38, 0: 60, 1: 28}:
        raise ValueError("Different charge mixture")
    for r in records:
        d = r["distance"]
        raw = np.array([d["source"], d["generated"]], dtype=float)
        if not np.isfinite(raw).all() or min(raw) < 0 or (min(raw) >= 0.1) != ("target" in r):
            raise ValueError("Invalid mapped separation")
        if "target" in r and not 0 <= d["symmetry"] <= min(raw) + 1e-9:
            raise ValueError("Invalid symmetry-aware separation")
        for k in ("source", "target"):
            if k in r and set(r[k]["scores"]) != set(MODELS):
                raise ValueError("Unexpected model in frozen-panel comparison")
    separate = [r for r in pairs if r["distance"]["symmetry"] >= 0.1]
    if len(separate) != 101:
        raise ValueError("Wrong symmetry subgroup")
    sets = {
        "": pairs,
        "/distinct": separate,
        "/near": [r for r in pairs if r["distance"]["symmetry"] < 0.1],
        **{f"/q={q}": [r for r in pairs if r["net"] == q] for q in (-1, 0, 1)},
    }
    groups = {"source/all": summarize(records, "source")}
    for label, rows in sets.items():
        for phase in PHASES:
            groups[phase + label] = summarize(rows, phase)
    gates = {k: groups[k]["paired"]["c8a-minus-b8m"]["both"] for k in PHASES}
    return dict(groups=groups, gates=gates, passed=all(gates.values()))
