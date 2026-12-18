"""Recompute resource accounting from the raw 200 ms process telemetry."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def derive(file, history):
    with file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = (
        "utc_seconds",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "power.draw",
        "temperature.gpu",
    )
    t, util, bw, mem, total, power, temp = np.asarray(
        [[float(r[k]) for k in names] for r in rows]
    ).T
    if not (
        np.all(np.diff(t) > 0)
        and np.isfinite([t, util, bw, mem, total, power, temp]).all()
        and np.all((util >= 0) & (util <= 100))
        and np.all(total == 81920)
        and np.all((0 < mem) & (mem < total))
    ):
        raise ValueError("Invalid device telemetry")
    mask = np.zeros(len(t), bool)
    for event in history[1:]:
        m = event["device"]
        # The training monitor drops the first second to avoid overlapping samples.
        block = (t >= m["start"] + 1) & (t <= m["end"])
        if np.any(mask & block) or block.sum() != m["samples"]:
            raise ValueError("Mismatched training timestamps")
        for key, x in zip(names[1:], (util, bw, mem, total, power, temp), strict=True):
            stats = m["metrics"][key]
            data = x[block]
            np.testing.assert_allclose(
                [data.mean(), np.median(data), data.min(), data.max()],
                [stats[k] for k in ("mean", "median", "min", "max")],
                rtol=0,
                atol=1e-10,
            )
        mask |= block
    last = history[-1]["device"]["end"]

    def summary(keep):
        return dict(
            samples=int(keep.sum()),
            mean_utilization=float(util[keep].mean()),
            p05_utilization=float(np.quantile(util[keep], 0.05)),
            mean_memory_utilization=float(bw[keep].mean()),
            peak_mib=float(mem[keep].max()),
            mean_watts=float(power[keep].mean()),
            max_temperature_c=float(temp[keep].max()),
        )

    return dict(
        source=hashlib.sha256(file.read_bytes()).hexdigest(),
        span_s=float(t[-1] - t[0]),
        maximum_gap_s=float(np.diff(t).max()),
        sampled_board_kwh=float(np.trapezoid(power, t) / 3600000),
        training=summary(mask),
        process=summary(np.ones(len(t), bool)),
        post_training=summary(t > last) if np.any(t > last) else None,
    )


def read(root):
    (file,) = (root / "telemetry").glob("b8m2-train-*/samples.csv")
    rows = [
        json.loads(line) for line in (root / "runs/b8m2/metrics.jsonl").read_text().splitlines()
    ]
    if [v["step"] for v in rows] != list(range(0, 36921, 4615)):
        raise ValueError("Incomplete B8-M history")
    return derive(file, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    if not (a.root / "runs/b8m2/complete.json").is_file():
        p.error("Expected the full training-set replay")
    rec = read(a.root)
    print(rec)
    (a.root / "analysis/telemetry.json").write_text(
        json.dumps(rec, indent=2, allow_nan=False) + "\n"
    )
