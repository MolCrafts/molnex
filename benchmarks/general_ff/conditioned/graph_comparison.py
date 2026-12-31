"""Exploratory graph-only contrast across the two disjoint primary panels."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from consensus.statistics_c8 import difference

COUNTS = {"old_primary": 576, "primary": 432}
SINGLE = {"small": 96, "medium": 96}


def tabulate(records):
    used = [r for r in records if r["subset"] in COUNTS]
    if (
        Counter(r["subset"] for r in used) != COUNTS
        or len({r["group"] for r in used}) != 1008
        or len({r["uid"] for r in used}) != 1008
    ):
        raise ValueError("Expected the 1,008 separate primary scaffolds")
    groups = {}
    for k in COUNTS:
        sample = [r for r in used if r["subset"] == k]
        expected = SINGLE if k == "old_primary" else {"medium": 144}
        if Counter(r["band"] for r in sample) != {
            f"{s}_{q}": n for s, n in expected.items() for q in (-1, 0, 1)
        }:
            raise ValueError("Imbalanced sizes")
        for r in sample:
            size = r["band"].split("_")[0]
            lo, hi = (8, 18) if size == "small" else (19, 34)
            if not lo <= r["n"] <= hi or r["band"] != f"{size}_{r['net']}":
                raise ValueError("Changed primary size")
        groups[k] = sample
        if k == "old_primary":
            for size in SINGLE:
                groups[k + "/" + size] = [r for r in sample if r["band"].startswith(size + "_")]
    groups["combined"] = used
    groups["combined/medium"] = [r for r in used if r["band"].startswith("medium_")]
    out = {}
    for k, sample in groups.items():
        ordered = sorted(sample, key=lambda r: r["group"])
        metrics = {
            m: np.array([r["scores"][m][:2] for r in ordered]) for m in ("b7s", "b7e", "b8m")
        }
        if any(
            v.shape != (len(ordered), 2) or not np.isfinite(v).all() or (v < 0).any()
            for v in metrics.values()
        ):
            raise ValueError("Inconsistent graph-only errors")
        out[k] = dict(
            count=len(sample),
            mean={m: x.mean(0).tolist() for m, x in metrics.items()},
            paired={m: difference(metrics["b8m"], metrics[m]) for m in ("b7s", "b7e")},
        )
    return out


def collect(root):
    data = []
    source = {}
    for k in ("historical", "primary"):
        meta = json.loads((root / (k + ".json")).read_bytes())
        records = (root / (k + "-records.json")).read_bytes()
        source[k] = hashlib.sha256(records).hexdigest()
        if meta["results"] != source[k]:
            raise ValueError("Different underlying records")
        data.extend(json.loads(records))
    out = tabulate(data)
    record = dict(exploratory=True, source=source, groups=out)
    (root / "graph-only.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    for k, v in out.items():
        print(
            k,
            v["count"],
            np.round([v["paired"]["b7s"][p] for p in ("mean", "lower", "upper")], 5).tolist(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    collect(parser.parse_args().analysis)
