"""Rebuild the GPU summary using only NVML samples and timed-step records."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

CAPS = (4096, 8192, 16384, 32768, 65536)


def get(path):
    return json.loads(path.read_bytes())


def check(samples, window):
    start, end = window["start"], window["end"]
    captured = [s for s in samples if start + 1 <= s["utc_seconds"] <= end]
    if len(captured) != window["samples"] or len(captured) < 8:
        raise ValueError("Short or inconsistent measurement")
    for k, recorded in window["metrics"].items():
        values = [s[k] for s in captured]
        calc = dict(
            mean=statistics.mean(values),
            median=statistics.median(values),
            min=min(values),
            max=max(values),
        )
        if not all(math.isclose(recorded[k], v, abs_tol=1e-7) for k, v in calc.items()):
            raise ValueError("Mismatch between CSV and sampler")
    means = {k: v["mean"] for k, v in window["metrics"].items()}
    return dict(
        start=start,
        end=end,
        seconds=end - start,
        samples=len(captured),
        gpu_busy_pct=means["utilization.gpu"],
        memory_busy_pct=means["utilization.memory"],
        memory_used_GiB=means["memory.used"] / 1024,
        total_GiB=means["memory.total"] / 1024,
        power_W=means["power.draw"],
        max_power_W=means["power.limit"],
        sm_MHz=means["clocks.sm"],
    )


def build(root):
    with (root / "samples.csv").open() as f:
        samples = [{k: float(v) for k, v in raw.items()} for raw in csv.DictReader(f)]
    if any(b["utc_seconds"] <= a["utc_seconds"] for a, b in zip(samples, samples[1:])):
        raise ValueError("Clock discontinuity")
    preload = get(root / "load.json")
    out = dict(
        device=preload["device"],
        torch=preload["torch"],
        n_samples=len(samples),
        inference="short training replay, distinct allocation",
        load=check(samples, preload["load"]),
        resident_GiB=preload["resident"],
    )
    for arm in ("b7s", "b7e"):
        rows = []
        for cap in CAPS:
            row = get(root / f"{arm}-{cap}.json")
            if row["arm"] != arm or row["capacity"] != cap or row["warmup"] != 24:
                raise ValueError("Mismatched input")
            row.update(check(samples, row.pop("smi")))
            if abs(row["step_ms"] * row["steps"] / 1000 - row["seconds"]) > 1e-6:
                raise ValueError("Timing mismatch")
            n = row["molecules_s"] * row["seconds"]
            atoms = row["atoms_s"] * row["seconds"]
            if (
                abs(n - round(n)) + abs(atoms - round(atoms)) > 1e-5
                or abs(atoms - cap * row["steps"] * row["fill"]) > 1e-4
            ):
                raise ValueError("Throughput mismatch")
            row.update(
                molecules=round(n),
                atoms=round(atoms),
                speed_ratio=row["molecules_s"] / rows[0]["molecules_s"] if rows else 1,
            )
            rows.append(row)
        out[arm] = rows
        prof = get(root / f"{arm}-profile.json")
        out[arm + "_profile"] = {k: v for k, v in prof.items() if k != "top"}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    doc = build(a.source)
    a.dest.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(doc["device"], doc["n_samples"])
    for arm in ("b7s", "b7e"):
        for r in doc[arm]:
            print(
                arm,
                r["capacity"],
                *[
                    round(r[k], 3)
                    for k in (
                        "molecules_s",
                        "speed_ratio",
                        "gpu_busy_pct",
                        "memory_used_GiB",
                        "power_W",
                    )
                ],
            )
        print(doc[arm + "_profile"])


if __name__ == "__main__":
    main()
