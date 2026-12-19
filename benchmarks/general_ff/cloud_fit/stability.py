"""Numerical stress test of Slater overlap energy and gradients, offline CPU only.

The historical implementation is loaded only if an exact copy is supplied.
Use an independent spherical-density expression and complex steps as reference.
This microbenchmark is not a trajectory or an evaluation of model accuracy.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import torch
from spherical import overlap_loss

from molpot.potentials.elec import slater
from nonbonded.identity import digest, save

ORIGINAL = "dea2a99657a209dabf19f837127526aa4da7a99e939507c0ba73fe17f150978c"


def baseline(file):
    if digest(file) != ORIGINAL:
        raise ValueError("Expected the previous Slater implementation")
    spec = importlib.util.spec_from_file_location("prior_overlap", file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.slater_overlap


def build(fn):
    def evaluate(r, a, b):
        e = fn(r, a, b)
        return e.sum(), e

    return torch.func.grad_and_value(evaluate, argnums=(0, 1, 2), has_aux=True)


def samples(dtype, n):
    torch.manual_seed(137)
    r = torch.rand(n, dtype=dtype) * 4.0 + 0.65
    a = torch.rand(n, dtype=dtype) * 2.9 + 2.85
    b = torch.rand(n, dtype=dtype) * 2.9 + 2.85
    b[: n // 2] = a[: n // 2] * (0.99 + torch.rand(n // 2, dtype=dtype) * 0.02)
    b[: n // 8] = a[: n // 8]
    return r, a, b


def reference(args):
    x = [t.double().numpy() for t in args]

    def overlap(r, a, b):
        return (1 - overlap_loss(r * a, r * b)) / r

    values = [overlap(*x)]
    for i in range(3):
        shifted = x.copy()
        shifted[i] = x[i] + 1.0e-21j
        values.append(np.imag(overlap(*shifted)) / 1.0e-21)
    return values


def run(out, legacy=None):
    torch.set_num_threads(1)
    n = 65536
    report = dict(
        code=digest(Path(__file__)),
        current=digest(Path(slater.__file__)),
        torch=torch.__version__,
        affinity=sorted(os.sched_getaffinity(0)),
        threads=torch.get_num_threads(),
        count=n,
        seed=137,
        metrics={},
    )
    versions = {"current": slater.slater_overlap}
    if legacy:
        versions["previous"] = baseline(legacy)
        report["previous"] = ORIGINAL
    for dtype in (torch.float32, torch.float64):
        kernels = {}
        stats = {}
        args = samples(dtype, n)
        ref = reference(args)
        for name, op in versions.items():
            fn = build(op)
            trace = torch._dynamo.explain(fn)(*args)
            if trace.graph_count != 1 or trace.graph_break_count != 0:
                raise ValueError("Graph break")
            kernels[name] = torch.compile(fn, fullgraph=True, dynamic=False)
            grad, (_, y) = kernels[name](*args)
            worst = [float(abs(v.numpy() - z).max()) for v, z in zip((y, *grad), ref, strict=True)]
            if name == "current" and not max(worst) < (
                5.0e-6 if dtype == torch.float32 else 1.0e-12
            ):
                raise ValueError(("Incorrect compiled output", worst))
            stats[name] = dict(
                maximum=worst,
                negatives=int((y < 0).sum()),
                graphs=trace.graph_count,
                breaks=trace.graph_break_count,
                groups=[],
            )
            print(dtype, name, worst, flush=True)
        # Reverse the timing order on alternating rounds. Record every block.
        for j in range(10):
            for name in list(kernels)[:: 1 if j % 2 == 0 else -1]:
                fn = kernels[name]
                fn(*args)
                start = time.perf_counter()
                for _ in range(32):
                    fn(*args)
                stats[name]["groups"].append((time.perf_counter() - start) * 1000 / 32)
        for name, s in stats.items():
            s["median_ms"] = float(np.median(s["groups"]))
            print(name, s["median_ms"], flush=True)
        report["metrics"][str(dtype)] = stats
    print(save(out, report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--legacy", type=Path)
    run(**vars(p.parse_args()))
