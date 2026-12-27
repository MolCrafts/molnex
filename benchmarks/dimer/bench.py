"""Latency / throughput of one model on one GPU: full E+F from device coordinates.

Clock: per call, inputs already on the device, ``torch.cuda.synchronize()``
after the outputs exist; no host transfer and no integrator. Reports eager and
``Compiler(cuda_graphs=True)`` for batch 1, 128 and 1024 on C1, C5 and mixed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from data import SYSTEMS, load
from infer import DimerPotential
from metrics import evaluate
from models import build

p = argparse.ArgumentParser()
p.add_argument("--run", help="run directory name with ema.pt")
p.add_argument("--model", default="mace")
p.add_argument("--cfg", default="{}")
p.add_argument("--batches", default="1,128,1024")
p.add_argument("--reps", type=int, default=3)
p.add_argument("--no-compile", action="store_true")
p.add_argument("--no-eager", action="store_true")
p.add_argument("--device", default="cuda")
p.add_argument("--mode", default="reduce-overhead", help="inductor mode of the compiled graph (max-autotune tunes the kernels)")
p.add_argument("--tf32", action="store_true", help="allow TF32 matmul (scored with --check)")
p.add_argument("--prune", type=float, default=0.0, help="drop pairs beyond the cutoff: capacity = mean + PRUNE sigma of the training pair count (0 = off)")
p.add_argument("--tag", default="")
p.add_argument("--check", action="store_true", help="score the dev set through the compiled graph (batch 128)")
a = p.parse_args()
dev = torch.device(a.device)
torch.backends.cuda.matmul.allow_tf32 = a.tf32
torch.backends.cudnn.allow_tf32 = a.tf32
runs = Path(__file__).parent / "runs"
data = {s: load("dev", s, dev) for s in SYSTEMS}
if a.run:
    make = lambda compiled: DimerPotential.load(a.run, dev, compiled=compiled, prune=a.prune, mode=a.mode)  # noqa: E731
else:
    cfg = json.loads(a.cfg)
    model = build(a.model, cfg, shift=0.0, scale=1.0).to(dev).eval().requires_grad_(False)
    z = {s: d["z"] for s, d in data.items()}
    make = lambda compiled: DimerPotential(model, float(cfg.get("r_max", 5.0)), z, compiled=compiled, prune=a.prune, mode=a.mode, typed=cfg.get("roles", False))  # noqa: E731


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def clock(call, s, b, reps):
    x = data[s]["x"]
    n = x.shape[0] // b
    for k in range(min(n, 8)):  # warm-up, includes compilation
        call(s, x[k * b : (k + 1) * b].clone())
    sync()
    ts = []
    for _ in range(reps):
        for k in range(n):
            xb = x[k * b : (k + 1) * b].clone()
            sync()
            t = time.perf_counter()
            e, f = call(s, xb)
            sync()
            ts.append(time.perf_counter() - t)
    return ts


res = {"gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__}
for name, compiled in (() if a.no_eager else (("eager", False),)) + (() if a.no_compile else (("graph", True),)):
    call = make(compiled)
    res["params"] = sum(q.numel() for q in call.model.parameters())
    for b in map(int, a.batches.split(",")):
        row = {}
        for s in SYSTEMS:
            reps = a.reps if b == 1 else max(a.reps, 20 * b // 512 + 3)
            xs = data[s]["x"]
            if b > xs.shape[0]:
                data[s]["x"] = xs.repeat(b // xs.shape[0] + 1, 1, 1)
            ts = clock(call, s, b, reps)
            data[s]["x"] = xs
            row[f"C{s}_ms"] = 1e3 * statistics.mean(ts)
            row[f"C{s}_med_ms"] = 1e3 * statistics.median(ts)
            row[f"C{s}_p99_ms"] = 1e3 * sorted(ts)[int(0.99 * (len(ts) - 1))]
        if a.prune > 0:
            n = {s: call.framer[s].n for s in SYSTEMS}
            row["kept"] = sum((call.capacity(s, b) or b * n[s] * (n[s] - 1)) for s in SYSTEMS) / sum(b * n[s] * (n[s] - 1) for s in SYSTEMS)
            row["fallback"] = call.fallbacks / max(call.calls, 1)
            call.calls = call.fallbacks = 0
        row["mixed_ms"] = (row["C1_ms"] + row["C5_ms"]) / 2
        row["med_pairs_per_s"] = b / ((row["C1_med_ms"] + row["C5_med_ms"]) / 2e3)
        row["pairs_per_s"] = b / (row["mixed_ms"] / 1e3)
        res[f"{name}_b{b}"] = row
        print(name, b, json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
    if a.run and a.check and name == "graph":
        def scored(s, x):
            e, f = call(s, x.clone())
            return e.detach().clone(), f.detach().reshape(x.shape).clone()

        m = evaluate(scored, "dev", dev)
        res["dev_compiled"] = m
        print("dev(compiled)", json.dumps(m), flush=True)
if a.run:
    (runs / a.run / (f"bench{a.tag}.json" if not (a.prune or a.tf32) else f"bench.prune{a.prune:g}{'.tf32' if a.tf32 else ''}{a.tag}.json")).write_text(json.dumps(res, indent=1))
