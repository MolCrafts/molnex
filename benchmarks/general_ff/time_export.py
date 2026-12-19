"""Time preparation separately from native dynamics, on already verified fixtures."""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from packed import sha
from parameterize import build
from train import read_json, save_json


def profile(source, model, count=15):
    folder = source / "original"
    req = source / "templates.json"
    expected = read_json(source / "package/manifest.json")
    durations = []
    with tempfile.TemporaryDirectory() as temp:
        for index in range(count + 1):
            start = time.perf_counter()
            report = build(folder, req, model, Path(temp) / str(index))
            durations.append(time.perf_counter() - start)
            if (
                report["inputs"]["model"] != expected["inputs"]["model"]
                or report["files"]["system.data"] != expected["files"]["system.data"]
            ):
                raise ValueError("Benchmark produced a different table")
    return dict(
        samples=count,
        first_s=durations[0],
        warm_p50_s=float(np.median(durations[1:])),
        warm_p95_s=float(np.percentile(durations[1:], 95)),
        times_s=durations[1:],
        model=sha(model),
        input=sha(folder / "system.data"),
        output=report["files"]["system.data"],
        threads=1,
        instances=report["molecules"],
        unique=report["inferences"],
        method=(
            "One process. Includes model load, inference, projection, assembly, hashes and "
            "writes to temporary local disk. Excludes interpreter startup, cleanup and MD."
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "model", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    summary = profile(a.source, a.model)
    save_json(summary, a.output)
    print(summary)
