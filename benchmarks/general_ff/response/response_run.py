"""Three-arm preflight, fresh-process recovery and separately authorized fitting."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch._dynamo

from response_checks import physics, small_set
from response_core import (
    ARMS,
    CAP,
    CAPS,
    CLIP,
    SEED,
    compute,
    initialize,
    optimizer_for,
    plan,
    step,
)
from response_fit import STEPS, fit, key, validate, write
from response_gate import configure, dataset, evidence, require_go
from tensor_source import digest, load


def bench(d, arm, capacity, label, n):
    net = initialize(arm, d.device)
    optimizer, scheduler = optimizer_for(net, STEPS)
    ids = d.ids("train")
    t0 = time.perf_counter()
    if n:
        # Throughput ceiling of a full solve bucket. Only this microbenchmark resamples.
        found = ids[d.sizes[ids] == n]
        sampled = np.random.default_rng(SEED).choice(found, size=16 * (capacity // n))
        raw = plan(d.sizes, sampled, capacity, SEED)
    else:
        raw = plan(d.sizes, ids, capacity, SEED)
    blocks = d.to_device(raw)
    torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    for b in blocks[:4]:
        step(net, d.batch(b, arm), optimizer, scheduler)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for b in blocks:
        d.batch(b, arm)
    torch.cuda.synchronize()
    assembly = (time.perf_counter() - start) * 1000 / len(blocks)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    results = torch.stack([step(net, d.batch(b, arm), optimizer, scheduler) for b in blocks])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    r = results.cpu().numpy()
    if not np.isfinite(r).all() or r[:, 6].max():
        raise ValueError("Unstable training")
    used = sum(a * k for a, _, k in blocks)
    count = sum(k for _, _, k in blocks)
    return dict(
        cap=capacity,
        bucket=label,
        atoms_per_molecule=n,
        resampled=bool(n),
        steps=len(blocks),
        max_grad=float(r[:, 3].max()),
        peak=peak,
        clip_fraction=float((r[:, 3] > CLIP).mean()),
        solver_status=float(r[:, 6].max()),
        seconds=seconds,
        step_ms=1000 * seconds / len(blocks),
        assembly_ms=assembly,
        plan_seconds=setup,
        actual_atoms=used,
        actual_count=count,
        molecules_s=count / seconds,
        atoms_s=used / seconds,
        fill=used / (capacity * len(blocks)),
    )


def calibrate(d, audit, cfg, folder):
    folder.mkdir(exist_ok=False)
    write(cfg, folder / "config.json")
    arm = cfg["arm"]
    net = initialize(arm, d.device)
    blocks = d.to_device(plan(d.sizes, d.ids("train"), CAP, SEED))
    graph = torch._dynamo.explain(compute)(net, d.batch(blocks[0], arm))
    if graph.graph_count != 1 or graph.graph_break_count != 0:
        raise RuntimeError(f"Graph breaks {graph.break_reasons}")
    checks = dict(
        compile=dict(graphs=graph.graph_count, breaks=graph.graph_break_count),
        audit=audit,
        initial=validate(net, d),
        parity=physics(d, arm),
        synthetic=small_set(d, arm, True),
        real=small_set(d, arm, False),
    )
    write(checks, folder / "checks.json")
    print(
        arm,
        "parity and tiny",
        checks["synthetic"]["fraction"],
        checks["real"]["fraction"],
        flush=True,
    )
    perfs = []
    for cap in CAPS:
        for label, count in (("small", 9), ("medium", 15), ("large", 21), ("epoch", 0)):
            row = bench(d, arm, cap, label, count)
            print(arm, label, cap, row["step_ms"], row["molecules_s"], row["peak"], flush=True)
            perfs.append(row)
    write(perfs, folder / "performance.json")
    fit(d, cfg, folder / "smoke", smoke=True)
    write(
        dict(pid=os.getpid(), key=key(cfg), checkpoint=digest(folder / "smoke/last.pt")),
        folder / "resume_point.json",
    )


def recover(d, cfg, folder):
    record = load(folder / "resume_point.json")
    if (
        record["pid"] == os.getpid()
        or record["key"] != key(cfg)
        or record["checkpoint"] != digest(folder / "smoke/last.pt")
        or key(load(folder / "config.json")) != key(cfg)
    ):
        raise ValueError("Expected a fresh process and the matching previous calibration")
    fit(d, cfg, folder / "smoke", smoke=True, resume=True)
    report = dict(
        arm=cfg["arm"],
        decision="GO",
        pid=os.getpid(),
        parent=cfg["parent"],
        key=key(cfg),
        evidence=evidence(cfg, folder),
    )
    write(report, folder / "signoff.json")
    print("recovered", cfg["arm"], report["key"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["calibrate", "recover", "train", "resume"])
    args = p.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    d, audit = dataset(root, "cuda")
    print(
        "loaded",
        time.perf_counter() - start,
        d.sizes.shape,
        torch.cuda.memory_allocated(),
        flush=True,
    )
    configs = {arm: configure(d, audit, arm) for arm in ARMS}
    if args.action in {"train", "resume"}:
        for arm in ARMS:
            require_go(configs[arm], root / "calibration" / arm)
    for arm in ARMS:
        cfg = configs[arm]
        proof = root / "calibration" / arm
        if args.action == "calibrate":
            calibrate(d, audit, cfg, proof)
        elif args.action == "recover":
            recover(d, cfg, proof)
        else:
            folder = root / "runs" / arm
            resume = args.action == "resume"
            if resume and (folder / "complete.json").exists():
                note = load(folder / "complete.json")
                if (
                    note["key"] != key(cfg)
                    or note["model"] != digest(folder / "model.pt")
                    or note["step"] != STEPS
                ):
                    raise ValueError("Invalid completed run")
                continue
            fit(d, cfg, folder, resume=resume and (folder / "last.pt").is_file(), smoke=False)
            print("completed", arm, digest(folder / "model.pt"), flush=True)


if __name__ == "__main__":
    main()
