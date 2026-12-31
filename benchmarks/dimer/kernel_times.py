"""Per-operator CUDA time of one eager E+F call (largest contributors first)."""

import sys

import torch
from torch.profiler import ProfilerActivity, profile

COMPILED = sys.argv[2:3] == ["compiled"]
sys.argv = ["bench.py", "--run", sys.argv[1], "--no-compile", "--batches", "1"]
import runpy

g = runpy.run_path("bench.py", run_name="bench")
data = g["data"]
pot = g["make"](False)
if COMPILED:  # compiled graph without CUDA-graph replay, so kernels stay visible
    from infer import Entry
    from molix.compile import Compiler

    fn = Compiler(cuda_graphs=False, fullgraph=True, dynamic=False, donated_buffer=True)(Entry(pot.model, pot.framer[5], 1024, pot.r_max))

    def call(s, x):
        with torch.no_grad():
            return fn(x.reshape(-1, 3).requires_grad_(True))
else:
    call = pot
b = int(sys.argv[-1]) if False else 1024
x = data[5]["x"].repeat(3, 1, 1)[:b].clone()
for _ in range(3):
    call(5, x)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    for _ in range(5):
        call(5, x)
    torch.cuda.synchronize()
rows = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)
total = sum(e.self_device_time_total for e in rows)
print(f"total device time per call: {total / 5 / 1e3:.2f} ms")
for e in rows[:40]:
    print(f"{100 * e.self_device_time_total / total:5.1f}%  {e.self_device_time_total / 5 / 1e3:7.3f} ms  x{e.count // 5:<4d} {e.key[:110]}")
