"""The frozen B312 wheel under this benchmark's scoring and clock (RTX 5090 only).

Runs in its own environment (torch 2.8.0+cu128 + ``pcmlip5090`` 0.3.0), so it
imports nothing from molnex. Scores every split given with the ``metrics.py``
definitions and times graph replay per call exactly as ``bench.py`` does:
input clone outside the clock, ``synchronize`` before and after the call.
``raw`` is ``graph.replay`` (borrowed output buffers, no status check);
``checked`` is ``graph.evaluate`` (status + finiteness check, own outputs).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from pcmlip5090 import B312

HERE = Path(__file__).parent
PROJECT = Path("/mdata/lijichen/physics-mlip/lab/projects/configurable-mlip/work/scaling-5090/data")
p = argparse.ArgumentParser()
p.add_argument("--splits", default="dev,test")
p.add_argument("--batches", default="1,128,1024")
p.add_argument("--variant", default="batched")
p.add_argument("--reps", type=int, default=3)
p.add_argument("--tag", default="")
a = p.parse_args()


def load(split, c):
    d = np.load((HERE / "test" if split == "test" else PROJECT) / f"{split}-{c}.npz")
    return {k: torch.as_tensor(d[k], device="cuda") for k in ("x", "E", "F", "strong")}


res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "variant": a.variant}
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    models = {c: B312(c, variant=a.variant, capacity=4096).__enter__() for c in (1, 5)}
    for split in a.splits.split(","):
        acc, peak = {}, 0.0
        for c in (1, 5):
            d = load(split, c)
            e, f = models[c].evaluate(d["x"].double().contiguous())
            df, de, st = f - d["F"], (e - d["E"]) / d["x"].shape[1], d["strong"]
            peak = max(peak, df.abs().max().item())
            for k, v in (("F", df), ("E", de), (f"F_C{c}", df), ("F_strong", df[st]), ("F_ordinary", df[~st])):
                s, n = acc.get(k, (0.0, 0))
                acc[k] = (s + (v**2).sum().item(), n + v.numel())
        m = {k: (s / max(n, 1)) ** 0.5 for k, (s, n) in acc.items()}
        m["E"] *= 1000.0
        m["F_peak"] = peak
        res[split] = m
        print(split, json.dumps({k: round(v, 5) for k, v in m.items()}), flush=True)
    dev = {c: load("dev", c)["x"].double().contiguous() for c in (1, 5)}
    for b in map(int, a.batches.split(",")):
        row = {}
        for mode in ("raw", "checked"):
            for c in (1, 5):
                x = dev[c] if b <= len(dev[c]) else dev[c].repeat(b // len(dev[c]) + 1, 1, 1)
                graph = models[c].capture(x[:b].clone())
                call = graph.replay if mode == "raw" else graph.evaluate
                n = len(x) // b
                for k in range(min(n, 8)):
                    call(x[k * b : (k + 1) * b].clone())
                torch.cuda.synchronize()
                ts = []
                for _ in range(a.reps if b == 1 else max(a.reps, 20 * b // 512 + 3)):
                    for k in range(n):
                        xb = x[k * b : (k + 1) * b].clone()
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        call(xb)
                        torch.cuda.synchronize()
                        ts.append(time.perf_counter() - t)
                row[f"{mode}_C{c}_ms"] = 1e3 * statistics.mean(ts)
                row[f"{mode}_C{c}_med_ms"] = 1e3 * statistics.median(ts)
            row[f"{mode}_ms"] = (row[f"{mode}_C1_ms"] + row[f"{mode}_C5_ms"]) / 2
            row[f"{mode}_pairs_per_s"] = b / (row[f"{mode}_ms"] / 1e3)
            row[f"{mode}_med_pairs_per_s"] = b / ((row[f"{mode}_C1_med_ms"] + row[f"{mode}_C5_med_ms"]) / 2e3)
        res[f"b{b}"] = row
        print(b, json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
    for m in models.values():
        m.__exit__(None, None, None)
(HERE / "runs").mkdir(exist_ok=True)
(HERE / "runs" / f"B312-{a.variant}{a.tag}.json").write_text(json.dumps(res, indent=1))
