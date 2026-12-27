"""The fused cuEquivariance MACE-32 baseline under this benchmark's scoring and clock.

What it is: the frozen ``fit170-local`` MACE (32 channels, 38,560 FP32 parameters)
of the ``scaling-5090`` project, converted with ``fastmace.convert.convert(base,
fused=True)`` (cuEq 0.10.0 fused convolution + cuEq symmetric contraction), i.e.
the model recorded as ``fit170-cuEq-fused-32`` in the project's
``results/throughput/clocks.csv``. This script re-times it the way ``b312_ref.py``
times B312, so both can be compared on the same GPU session.

Scoring uses the ``metrics.py`` definitions on a direct (eager) FP32 call. Timing
is CUDA-graph replay per batch shape, as the project ran it (``latency.run.Replay``
/ ``delivery.calls.entry.Local``: eager warm-up, capture on a dedicated stream,
fixed input buffer, energy + forces by autograd inside the graph, TF32 off,
``float32_matmul_precision="highest"``, no autocast, no inference_mode). The clock
is the one in ``b312_ref.py``: input clone outside the clock, ``synchronize``
before and after the call. ``raw`` = copy of the batch into the graph's input
buffer + ``graph.replay()``, outputs left in the graph's own (borrowed) buffers,
no status or finiteness check. With ``--copy outside`` the input copy is moved
out of the clock (that is what the project's own ``Replay.time`` did).
Before timing, every captured graph is compared with the direct model call on a
batch it was not captured on; the largest differences go into the JSON.

Environment (own venv, nothing from molnex is imported):
``build/tools/fmace-venv`` = Python 3.12, torch 2.8.0+cu128, mace-torch 0.3.17,
e3nn 0.4.4, numpy 2.3.5. The seven pinned cuEq wheels are not installed there;
``fastmace.runtime.activate`` verifies them by hash and unpacks them into a
temporary directory for this process only (``--wheels``). Needs exactly one
visible RTX 5090 (``convert`` checks this).

The project is used read-only: its modules ``mace_baseline``, ``fastmace.runtime``
and ``fastmace.convert`` are imported via ``sys.path`` (bytecode writing is
switched off so no ``__pycache__`` appears there), and the dev data and pinned
weights are only read. The two in-process shims are the project's own
(``throughput/engine.py``): the FX flag alias that cuEq 0.10 expects, and
preloading torch's nvrtc/cuBLAS libraries.

    fmace-venv/bin/python fused_mace_ref.py [--batches 1,128,256,1024] [--tag .r1]
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # the baseline project must stay untouched

import argparse
import ctypes
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = Path("/mdata/lijichen/physics-mlip/lab/projects/configurable-mlip/work/scaling-5090")
p = argparse.ArgumentParser()
p.add_argument("--splits", default="dev")
p.add_argument("--batches", default="1,128,256,1024")
p.add_argument("--reps", type=int, default=3)
p.add_argument("--copy", choices=("inside", "outside"), default="inside",
               help="whether the copy into the graph's input buffer is timed")
p.add_argument("--wheels", default="/mdata/lijichen/physics-mlip/scratch/pcmlip-cueq-0.10.0")
p.add_argument("--tol", type=float, default=0.003, help="replay-vs-direct bound, |d|/(1+|ref|)")
p.add_argument("--tag", default="")
a = p.parse_args()

sys.path.insert(0, str(PROJECT))
from fastmace.runtime import activate  # noqa: E402

tmp = tempfile.TemporaryDirectory()  # kept until the process ends
versions = activate(Path(a.wheels), Path(tmp.name) / "site")  # before MACE is imported

import torch  # noqa: E402
from torch.fx import _symbolic_trace as fx  # noqa: E402

# cuEq 0.10 asks for the later name of torch 2.8's FX tracing flag.
if not hasattr(fx, "is_fx_symbolic_tracing"):
    fx.is_fx_symbolic_tracing = fx.is_fx_tracing
# libcue_ops resolves these by SONAME; take the ones torch itself ships.
libs = Path(torch.__file__).resolve().parents[1] / "nvidia"
handles = [
    ctypes.CDLL(str(libs / name))
    for name in ("cuda_nvrtc/lib/libnvrtc.so.12", "cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12")
]

from fastmace.convert import convert  # noqa: E402
from mace_baseline import load_frozen  # noqa: E402

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def load(split, c):
    d = np.load((HERE / "test" if split == "test" else PROJECT / "data") / f"{split}-{c}.npz")
    return {k: torch.as_tensor(d[k], device="cuda") for k in ("x", "E", "F", "strong")}


class Graph:
    """One CUDA graph of ``model(x, c)`` for a fixed batch shape."""

    def __init__(self, model, c, x):
        self.x = x.clone()
        for _ in range(4):  # eager warm-up: JIT kernels, autograd, allocator
            model(self.x, c)
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, stream=torch.cuda.current_stream()):
            self.out = model(self.x, c)

    def replay(self, x):
        self.x.copy_(x)
        self.g.replay()
        return self.out  # borrowed: overwritten by the next replay


def gap(out, ref):
    """Largest |out-ref|/(1+|ref|) and largest |out-ref| for energy and forces."""
    rel, ab = [], []
    for o, r in zip(out, ref, strict=True):
        if o.shape != r.shape or not torch.isfinite(o).all().item():
            raise ArithmeticError("replay output shape or finiteness")
        d = (o.double() - r.double()).abs()
        rel.append((d / (1 + r.double().abs())).max().item())
        ab.append(d.max().item())
    return rel, ab


res = {
    "model": "fit170-local, convert(base, fused=True)",
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "dtype": "float32",
    "tf32": False,
    "copy": a.copy,
    "versions": versions,
}
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    base = load_frozen("fit170-local", "cuda", torch.float32)
    model, info = convert(base, fused=True)
    res["convert"] = info
    print("converted", json.dumps({k: info[k] for k in ("conv_fusion", "convolution_methods", "symmetric_methods", "target_parameters")}), flush=True)
    for split in a.splits.split(","):
        acc, peak, dif = {}, 0.0, 0.0
        for c in (1, 5):
            d = load(split, c)
            x = d["x"].float().contiguous()
            e, f = model(x, c)
            # off-clock: the converted model against the native e3nn one, same weights
            dif = max(dif, *gap((e, f), base(x, c))[1])
            e, f = e.double(), f.double()
            df, de, st = f - d["F"], (e - d["E"]) / d["x"].shape[1], d["strong"]
            peak = max(peak, df.abs().max().item())
            for k, v in (("F", df), ("E", de), (f"F_C{c}", df), ("F_strong", df[st]), ("F_ordinary", df[~st])):
                s, n = acc.get(k, (0.0, 0))
                acc[k] = (s + (v**2).sum().item(), n + v.numel())
        m = {k: (s / max(n, 1)) ** 0.5 for k, (s, n) in acc.items()}
        m["E"] *= 1000.0
        m["F_peak"] = peak
        m["max_abs_vs_e3nn"] = dif
        res[split] = m
        print(split, json.dumps({k: round(v, 5) for k, v in m.items()}), flush=True)
    dev = {c: load("dev", c)["x"].float().contiguous() for c in (1, 5)}
    for b in map(int, a.batches.split(",")):
        row = {}
        for c in (1, 5):
            x = dev[c] if b <= len(dev[c]) else dev[c].repeat(b // len(dev[c]) + 1, 1, 1)
            n = len(x) // b
            graph = Graph(model, c, x[:b])
            # replay on a batch the graph was not captured on, against the direct call
            probe = x.roll(-max(1, b // 2), 0)[:b].clone()
            rel, ab = gap(graph.replay(probe), model(probe, c))
            if max(rel) > a.tol:
                raise ArithmeticError(("graph replay differs from direct call", b, c, rel))
            row[f"replay_C{c}_max_rel"] = max(rel)
            row[f"replay_C{c}_max_abs_E"], row[f"replay_C{c}_max_abs_F"] = ab
            for k in range(min(n, 8)):
                graph.replay(x[k * b : (k + 1) * b].clone())
            torch.cuda.synchronize()
            ts = []
            for _ in range(a.reps if b == 1 else max(a.reps, 20 * b // 512 + 3)):
                for k in range(n):
                    xb = x[k * b : (k + 1) * b].clone()
                    if a.copy == "outside":
                        graph.x.copy_(xb)
                        call = graph.g.replay
                    else:
                        call = lambda xb=xb: graph.replay(xb)  # noqa: E731
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    call()
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t)
            row[f"raw_C{c}_ms"] = 1e3 * statistics.mean(ts)
            row[f"raw_C{c}_med_ms"] = 1e3 * statistics.median(ts)
            del graph
        row["raw_ms"] = (row["raw_C1_ms"] + row["raw_C5_ms"]) / 2
        row["raw_pairs_per_s"] = b / (row["raw_ms"] / 1e3)
        row["raw_med_pairs_per_s"] = b / ((row["raw_C1_med_ms"] + row["raw_C5_med_ms"]) / 2e3)
        res[f"b{b}"] = row
        print(b, json.dumps({k: (round(v, 4) if v > 1e-3 else float(f"{v:.3g}")) for k, v in row.items()}), flush=True)
(HERE / "runs").mkdir(exist_ok=True)
(HERE / "runs" / f"fusedMACE32{a.tag}.json").write_text(json.dumps(res, indent=1))
