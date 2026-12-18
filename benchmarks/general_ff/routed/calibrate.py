"""Hardware checks and fresh-process restart before issuing any B7 run."""

from __future__ import annotations

import copy
import os
import time

import numpy as np
import torch
from train_scale import check_capacity

from density_batches import plan
from packed import sha
from routed.check_message import parity, tiny
from routed.fit_effective import CLIP, LR, fit, fresh, update
from train import (
    audit_dataset,
    fingerprint,
    load_weights,
    read_json,
    read_json_lines,
    require_go,
    save_json,
)
from verification import describe, sync

EVIDENCE = (
    "config.json",
    "parity.json",
    "overfit.json",
    "performance.json",
    "smoke/metrics.jsonl",
    "smoke/restored.json",
    "resume_point.json",
)


def benchmark(net, d, w):
    if d.device.type != "cuda":
        raise ValueError("Calibrate on the actual GPU")
    ranked = d.train[np.argsort(d.sizes[d.train, 0])]
    result = []
    for name, ids, capacity in (
        ("small", ranked[:2000], 4096),
        ("medium", ranked[len(ranked) // 2 : len(ranked) // 2 + 2000], 4096),
        ("large", ranked[-2000:], 4096),
        *(("mixed", d.train, k) for k in (2048, 4096, 8192)),
    ):
        model = copy.deepcopy(net)
        opt = torch.optim.AdamW(model.layers.parameters(), lr=LR, weight_decay=0.01)
        slots, counts, used, cap = plan(d, ids, capacity)
        loader = torch.as_tensor(slots, device=d.device)
        order = np.arange(120) % max(len(loader) - 1, 1)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(101)]
        torch.cuda.reset_peak_memory_stats()
        losses = []
        norms = []
        sync(d.device)
        for j, i in enumerate(order):
            if j == 20:
                sync(d.device)
                start = time.perf_counter()
            if j >= 20:
                events[j - 20].record()
            loss, _, norm = update(model, d.batch(loader[i], cap), w, opt)
            losses.append(loss)
            norms.append(norm)
        events[-1].record()
        sync(d.device)
        elapsed = time.perf_counter() - start
        timings = torch.tensor(
            [a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)]
        )
        start = time.perf_counter()
        for i in order[20:]:
            d.batch(loader[i], cap)
        sync(d.device)
        assembly = 10 * (time.perf_counter() - start)
        grad = torch.stack(norms)
        row = dict(
            group=name,
            capacity=cap,
            step_ms=describe(timings),
            assembly_ms=assembly,
            molecules_per_second=float(counts[order[20:]].sum() / elapsed),
            atoms_per_second=float(used[order[20:], 0].sum() / elapsed),
            peak_bytes=torch.cuda.max_memory_allocated(),
            loss=describe(torch.stack(losses)),
            grad=describe(grad),
            fraction_clipped=float((grad > CLIP).double().mean()),
        )
        result.append(row)
        print("benchmark", net.arm, row, flush=True)
        del opt, model
    return result


def calibrate(d, parent, cfg, folder):
    folder.mkdir(parents=True, exist_ok=False)
    save_json(cfg, folder / "config.json")
    model, w = fresh(d, cfg["arm"], parent)
    checks = parity(model, d, w, CLIP, parent, LR)
    save_json(checks, folder / "parity.json")
    print("parity ok", cfg["arm"], checks["breaks"], flush=True)
    small = tiny(model, d, w, LR, CLIP)
    save_json(small, folder / "overfit.json")
    first, end = small["trace"][0], small["trace"][-1]
    if end["loss"] >= 0.9 * first["loss"] or any(
        end["metrics"][i] >= first["metrics"][i] for i in (0, 1)
    ):
        raise ValueError("No tiny-set ESP/dipole learning signal")
    save_json(benchmark(model, d, w), folder / "performance.json")
    check_capacity(folder)
    key = fingerprint(cfg)
    fit(d, parent, cfg, key, folder / "smoke", smoke=True)
    ck = folder / "smoke/last.pt"
    save_json(dict(pid=os.getpid(), key=key, checkpoint=sha(ck)), folder / "resume_point.json")


def recover(root, d, parent, cfg, folder):
    point = read_json(folder / "resume_point.json")
    key = fingerprint(cfg)
    smoke = folder / "smoke"
    if (
        point["pid"] == os.getpid()
        or point["key"] != key
        or point["checkpoint"] != sha(smoke / "last.pt")
        or fingerprint(read_json(folder / "config.json")) != key
    ):
        raise ValueError("Stale or non-independent restart")
    check_capacity(folder)
    fit(d, parent, cfg, key, smoke, smoke=True, resume=True)
    hist = read_json_lines(smoke / "metrics.jsonl")
    if (
        [r["step"] for r in hist] != [0, 160, 320]
        or hist[-1]["probe_loss"] >= hist[0]["probe_loss"]
        or np.dot(hist[-1]["val"], list(cfg["weights"].values()))
        >= np.dot(hist[0]["val"], list(cfg["weights"].values()))
    ):
        raise ValueError("Smoke loss failed to improve on training and validation graphs")
    (smoke / "last.tmp").write_bytes(b"interrupted write")
    restored = load_weights(smoke / "last.pt", "cpu")
    if restored["step"] != 320 or restored["history"] != hist:
        raise ValueError("Atomic checkpoint recovery failed")
    (smoke / "last.tmp").unlink()
    report = dict(
        decision="GO",
        scope=cfg["arm"],
        key=key,
        training=cfg["training"],
        parent=cfg["parent"],
        device_bytes=torch.cuda.get_device_properties(0).total_memory,
        resident_bytes=torch.cuda.memory_allocated(),
        physical_check=audit_dataset(root),
        evidence={k: sha(folder / k) for k in EVIDENCE},
    )
    save_json(report, folder / "signoff.json")
    require_go(cfg, folder)
    print("verified", cfg["arm"], key, flush=True)
