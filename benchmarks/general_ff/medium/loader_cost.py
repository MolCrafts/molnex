"""Compare two CPU export loaders. All weights, requests, and receipts are identical."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import tempfile
from pathlib import Path

from cli_cost import benchmark, digest

BEFORE = "96115923fdc9852379cb221e63ccbef5a6d9112de526dae00584e18c9127f840"


def prepare(kit, root, before):
    if digest(before) != BEFORE:
        raise ValueError("Different baseline implementation")
    kits = {}
    for name in ("original", "optimized"):
        copy = root / name
        shutil.copytree(kit / "src", copy / "src", ignore=shutil.ignore_patterns("__pycache__"))
        for path in ("examples", "proof", "weights"):
            os.symlink((kit / path).resolve(), copy / path, target_is_directory=True)
        if name == "original":
            shutil.copyfile(before, copy / "src/medium/shards.py")
        kits[name] = copy
    changed = {
        p.relative_to(kit / "src")
        for p in (kit / "src").rglob("*.py")
        if digest(p) != digest(kits["original"] / "src" / p.relative_to(kit / "src"))
    }
    if changed != {Path("medium/shards.py")}:
        raise ValueError("Not a matched change")
    return kits


def compare(kit, before, work, pairs=6):
    observations = []
    with tempfile.TemporaryDirectory(dir=work) as cwd:
        root = Path(cwd)
        kits = prepare(kit, root, before)
        for i in range(pairs):
            order = list(kits)[:: 1 if i % 2 == 0 else -1]
            row = {}
            for name in order:
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    row[name] = benchmark("table", kits[name], None, None, Path(tmp))
            if row["original"]["proof"] != row["optimized"]["proof"]:
                raise ValueError("Export changed")
            observations.append(row)
            print(
                i,
                [(name, round(x["wall"], 3), round(x["peak_mib"], 1)) for name, x in row.items()],
                flush=True,
            )
    summary = {}
    for k in ("wall", "peak_mib"):
        original = [v["original"][k] for v in observations]
        optimized = [v["optimized"][k] for v in observations]
        ratios = [a / b for a, b in zip(optimized, original, strict=True)]
        summary[k] = dict(
            original=statistics.median(original),
            optimized=statistics.median(optimized),
            paired_median_ratio=statistics.median(ratios),
            fewer=sum(x < 1 for x in ratios),
        )
    return dict(
        original=BEFORE,
        optimized=digest(kit / "src/medium/shards.py"),
        pairs=observations,
        summary=summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "before", "work", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    result = compare(a.kit, a.before, a.work)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary"])
