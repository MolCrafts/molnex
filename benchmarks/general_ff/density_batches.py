"""Deterministic capacity-limited graph packing and timing on real data."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from permanent import objective
from train import SEED
from verification import describe, sync


def plan(dataset, ids, capacity=4096):
    """Whole molecules, no drops. Reserve at least one isolated ghost atom."""
    ids = np.asarray(ids, dtype=np.int64)
    if not len(ids) or ids.min() < 0 or ids.max() >= dataset.sentinel:
        raise ValueError("Bad graph order")
    cap = np.array([capacity - 1, capacity + capacity // 8 - 1])
    limit = capacity // 16
    end = dataset.sizes[ids].cumsum(0)
    prefix = np.vstack([np.zeros(2, dtype=end.dtype), end])
    offset = 0
    spans = []
    while offset < len(ids):
        last = min(
            offset + limit,
            *(
                int(col.searchsorted(v, side="right"))
                for col, v in zip(end.T, prefix[offset] + cap, strict=True)
            ),
        )
        if last <= offset:
            raise ValueError("A graph does not fit")
        spans.append((offset, last))
        offset = last
    slots = np.full((len(spans), limit), dataset.sentinel, dtype=np.int64)
    for k, (a, b) in enumerate(spans):
        slots[k, : b - a] = ids[a:b]
    first, last = np.array(spans).T
    used = prefix[last] - prefix[first]
    if not np.array_equal(ids, slots[slots != dataset.sentinel]) or (used > cap).any():
        raise ValueError("Invalid packing")
    return slots, last - first, used, tuple((cap + 1).tolist())


def epoch(d, number, capacity):
    order = np.random.default_rng(SEED + number).permutation(d.train)
    return plan(d, order, capacity)


def benchmark(net, d, w, clip):
    ranked = d.train[np.argsort(d.sizes[d.train, 0])]
    records = []
    for name, ids, capacity in (
        ("small", ranked[:2000], 4096),
        ("medium", ranked[len(ranked) // 2 : len(ranked) // 2 + 2000], 4096),
        ("large", ranked[-2000:], 4096),
        *(("mixed", d.train, c) for c in (2048, 4096, 8192)),
    ):
        model = copy.deepcopy(net)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        slots, counts, used, cap = plan(d, ids, capacity)
        loader = torch.as_tensor(slots, device=d.device)
        # Omit the partial final batch from steady-state performance samples.
        iters = np.arange(120) % max(len(loader) - 1, 1)
        if d.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        losses = []
        norms = []
        sync(d.device)
        samples = []
        for j, i in enumerate(iters):
            if j == 20:
                sync(d.device)
                start = time.perf_counter()
            if d.device.type == "cuda":
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                samples.append(event)
            else:
                samples.append(time.perf_counter())
            b = d.batch(loader[i], cap)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = objective(model, b, w)
            loss.backward()
            norms.append(
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            )
            opt.step()
            losses.append(loss.detach())
        if d.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            samples.append(event)
        else:
            samples.append(time.perf_counter())
        sync(d.device)
        elapsed = time.perf_counter() - start
        if d.device.type == "cuda":
            timings = [t.elapsed_time(u) for t, u in zip(samples[20:-1], samples[21:], strict=True)]
        else:
            timings = np.diff(samples[20:]) * 1000
        step_stats = describe(torch.as_tensor(timings))
        start = time.perf_counter()
        for i in iters[20:]:
            d.batch(loader[i], cap)
        sync(d.device)
        packing_ms = 10 * (time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated() if d.device.type == "cuda" else 0
        if peak and peak > 0.8 * torch.cuda.get_device_properties(0).total_memory:
            raise ValueError("Insufficient device memory margin")
        grad = torch.stack(norms)
        summary = dict(
            group=name,
            capacity=cap,
            step_ms=step_stats,
            assembly_ms=packing_ms,
            molecules_per_second=float(counts[iters[20:]].sum() / elapsed),
            atoms_per_second=float(used[iters[20:], 0].sum() / elapsed),
            peak_bytes=peak,
            loss=describe(torch.stack(losses)),
            grad=describe(grad),
            fraction_clipped=float((grad > clip).double().mean()),
        )
        print("benchmark", summary, flush=True)
        records.append(summary)
    return records
