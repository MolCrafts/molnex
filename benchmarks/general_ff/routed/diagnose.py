"""Bounded, instrumented replays. No writes into any original training run."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
from large_data import AllData

from density_batches import epoch
from routed.fit_effective import LR, fresh, learning_rate, update
from routed.train_routes import experiment, inputs, signed
from train import save_json

KEYS = (
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "power.draw",
    "power.limit",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
)


class Sampling:
    def __init__(self, folder):
        self.path = folder / "samples.csv"
        self.samples = []
        self.proc = subprocess.Popen(
            [
                "stdbuf",
                "-oL",
                "nvidia-smi",
                "--query-gpu=" + ",".join(KEYS),
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        with self.path.open("w") as f:
            w = csv.writer(f)
            w.writerow(["utc_seconds", *KEYS])
            for line in self.proc.stdout:
                values = [x.strip() for x in line.split(",")]
                if len(values) != len(KEYS):
                    print("smi warning", line.strip(), flush=True)
                    continue
                t = time.time()
                row = {}
                for k, v in zip(KEYS, values, strict=True):
                    try:
                        row[k] = float(v)
                    except ValueError:
                        continue
                self.samples.append((t, row))
                w.writerow([t, *values])
                f.flush()

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.thread.join(timeout=5)

    def report(self, begin, end):
        # Discard the first second to avoid crossing NVML sampling windows.
        data = [row for t, row in self.samples if begin + 1 <= t <= end]
        result = {}
        for k in KEYS:
            value = [x[k] for x in data if k in x]
            if value:
                result[k] = {
                    "mean": float(np.mean(value)),
                    "median": float(np.median(value)),
                    "min": min(value),
                    "max": max(value),
                }
        return dict(start=begin, end=end, seconds=end - begin, samples=len(data), metrics=result)


def replay(collector, d, parent, arm, capacity, steps):
    net, w = fresh(d, arm, parent)
    opt = torch.optim.AdamW(net.layers.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: learning_rate(i, 148136))
    mark = time.time()
    slots, lengths, used, cap = epoch(d, 0, capacity)
    loader = torch.as_tensor(slots, device=d.device)
    torch.cuda.synchronize()
    prep = time.time() - mark
    warm = 24
    if len(slots) <= warm + steps:
        raise ValueError("Benchmark exceeds a single epoch")
    partial = torch.zeros_like(w)
    grad = w.new_zeros(warm + steps)
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
    for j in range(warm + steps):
        if j == warm:
            torch.cuda.synchronize()
            begin = time.time()
        if j >= warm:
            events[j - warm].record()
        _, values, norm = update(net, d.batch(loader[j], cap), w, opt)
        sched.step()
        grad[j] = norm
        partial += values[: int(lengths[j])].sum(0)
    events[-1].record()
    torch.cuda.synchronize()
    end = time.time()
    peak = torch.cuda.max_memory_allocated() / 2**30
    times = [a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)]
    if not torch.isfinite(grad).all() or not torch.isfinite(partial).all():
        raise ValueError("Non-finite diagnostic")
    duration = end - begin
    timing = collector.report(begin, end)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(128):
        d.batch(loader[i], cap)
    torch.cuda.synchronize()
    assembly = (time.perf_counter() - t) * 1000 / 128
    return dict(
        arm=arm,
        capacity=capacity,
        steps=steps,
        warmup=warm,
        peak_GiB=peak,
        step_ms=duration * 1000 / steps,
        p50_ms=float(np.median(times)),
        p95_ms=float(np.quantile(times, 0.95)),
        epoch_plan_s=prep,
        assembly_ms=assembly,
        molecules_s=float(lengths[warm : warm + steps].sum()) / duration,
        atoms_s=float(used[warm : warm + steps, 0].sum()) / duration,
        fill=float(used[warm : warm + steps, 0].mean() / capacity),
        max_grad=float(grad.max()),
        smi=timing,
    )


def profile(d, parent, arm, dest):
    # This trace is diagnostic only. Unprofiled throughput is measured separately.
    model, w = fresh(d, arm, parent)
    opt = torch.optim.AdamW(model.layers.parameters(), lr=LR, weight_decay=0.01)
    slots, _, _, cap = epoch(d, 0, 4096)
    loader = torch.as_tensor(slots, device=d.device)
    for j in range(20):
        update(model, d.batch(loader[j], cap), w, opt)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as p:
        for j in range(32):
            with torch.profiler.record_function("assemble"):
                b = d.batch(loader[20 + j], cap)
            with torch.profiler.record_function("train_step"):
                update(model, b, w, opt)
        torch.cuda.synchronize()
    trace = dest / (arm + ".json")
    p.export_chrome_trace(str(trace))
    records = json.loads(trace.read_text())["traceEvents"]
    kernels = [r for r in records if r.get("cat") == "kernel" and "dur" in r]
    if not kernels:
        return dict(available=False)
    kernels.sort(key=lambda x: x["ts"])
    first = last = kernels[0]["ts"]
    active = 0.0
    total = {}
    for row in kernels:
        end = row["ts"] + row["dur"]
        active += max(0, end - max(row["ts"], last))
        last = max(last, end)
        k = row["name"]
        total[k] = total.get(k, 0) + row["dur"]
    return dict(
        available=True,
        kernels=len(kernels),
        profiled_fraction=active / (last - first),
        busy_ms_per_step=active / 32000.0,
        window_ms_per_step=(last - first) / 32000.0,
        top=[(k, v / 32000.0) for k, v in sorted(total.items(), key=lambda x: -x[1])[:20]],
    )


def run(root, out):
    torch.set_num_threads(4)
    device = torch.device("cuda")
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one visible GPU")
    out.mkdir(exist_ok=False)
    collector = Sampling(out)
    try:
        started = time.time()
        config, manifest, parent = inputs(root, device)
        for arm in ("b7s", "b7e"):
            signed(experiment(config, arm), root / "calibration" / arm)
        begin = time.time()
        d = AllData(root, device, manifest)
        torch.cuda.synchronize()
        loaded = collector.report(begin, time.time())
        save_json(
            dict(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                startup=begin - started,
                resident=torch.cuda.memory_allocated() / 2**30,
                load=loaded,
            ),
            out / "load.json",
        )
        print("load", loaded, flush=True)
        for capacity in (4096, 8192, 16384, 32768, 65536):
            for arm in ("b7s", "b7e"):
                count = (1536 if arm == "b7s" else 1024) * 4096 // capacity
                row = replay(collector, d, parent, arm, capacity, count)
                save_json(row, out / f"{arm}-{capacity}.json")
                print(
                    "steady",
                    arm,
                    capacity,
                    row["step_ms"],
                    row["molecules_s"],
                    row["smi"]["metrics"],
                    flush=True,
                )
        for arm in ("b7s", "b7e"):
            try:
                result = profile(d, parent, arm, out)
            except Exception as exc:
                result = dict(available=False, error=str(exc))
            save_json(result, out / (arm + "-profile.json"))
            print("profile", arm, str(result)[:140], flush=True)
    finally:
        collector.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
