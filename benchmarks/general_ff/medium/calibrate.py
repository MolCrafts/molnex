"""Bounded A100 sizing, tiny-set training, and verification of a fresh restart."""

from __future__ import annotations

import gc
import math
import os
import time

import numpy as np
import torch

from density_batches import plan
from medium.cache import COUNT, TRAINING
from medium.fit import CLIP, LR, SMOKE, Run, fresh, frozen_signature, optimizer, update
from medium.objective import METRICS, objective
from medium.verify import parity
from packed import caps, sha
from train import (
    SEED,
    audit_dataset,
    fingerprint,
    load_weights,
    read_json,
    read_json_lines,
    require_go,
    save_json,
)
from verification import describe

CAPS = (4096, 8192, 16384, 32768)
STEADY = 64
WARM = 16
TINY = 1024
EVIDENCE = (
    "config.json",
    "parity.json",
    "overfit.json",
    "performance.json",
    "smoke/metrics.jsonl",
    "smoke/restored.json",
    "resume_point.json",
    "data-audit.json",
)


def tiny(d, parents):
    model, w = fresh(parents, d.device)
    ids = d.train[:64]
    b = d.batch(d.indices(ids, len(ids)), caps(d.sizes[ids].sum(0)))
    opt = optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TINY)
    trace = []
    grad = []
    original = frozen_signature(model)
    for step in range(TINY + 1):
        if step in (0, 1, 8, 32, 128, 256, 512, 768, TINY):
            with torch.no_grad():
                loss, v, out = objective(model, b, w)
                drift = []
                for q in (out["effective"], out["physical"]["charge"]):
                    whole = q.new_zeros(64).index_add_(0, b["owner"], q * b["mask"])
                    drift.append(float((whole - b["net"]).abs().max()))
                record = dict(
                    step=step,
                    loss=float(loss),
                    mean=v.mean(0).tolist(),
                    p90=v.quantile(0.9, dim=0).tolist(),
                    drift=max(drift),
                    valence=float(out["physical"]["valence"][b["mask"]].min()),
                )
                if record["drift"] > 1e-10 or not record["valence"] > 0:
                    raise ValueError(record)
                trace.append(record)
                print("tiny", step, record["loss"], record["mean"], flush=True)
        if step < TINY:
            _, _, norm = update(model, b, w, opt)
            grad.append(norm)
            scheduler.step()
    if original != frozen_signature(model):
        raise ValueError("Changed frozen parameters")
    norms = torch.stack(grad)
    return dict(
        n=64, trace=trace, grad=describe(norms), clip_fraction=float((norms > CLIP).double().mean())
    )


def learnability(report):
    a, b = report["trace"][0], report["trace"][-1]
    if (
        a["step"] != 0
        or b["step"] != TINY
        or not b["loss"] < 0.90 * a["loss"]
        or any(b["mean"][k] >= a["mean"][k] for k in (0, 1, 3, 4, 5, 6, 7, 8))
    ):
        raise ValueError("No tiny-set improvement on each trainable output")


def cell(d, parents, ids, capacity, group, sampler):
    gc.collect()
    torch.cuda.empty_cache()
    model, w = fresh(parents, d.device)
    opt = optimizer(model)
    slots, lengths, used, cap = plan(d, ids, capacity)
    loader = torch.as_tensor(slots, device=d.device)
    order = np.arange(WARM + STEADY) % max(len(loader) - 1, 1)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(STEADY + 1)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    norms = []
    for j, i in enumerate(order):
        if j == WARM:
            torch.cuda.synchronize()
            begin = time.time()
        if j >= WARM:
            events[j - WARM].record()
        loss, _, norm = update(model, d.batch(loader[i], cap), w, opt)
        losses.append(loss)
        norms.append(norm)
    events[-1].record()
    torch.cuda.synchronize()
    end = time.time()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    ms = [x.elapsed_time(y) for x, y in zip(events[:-1], events[1:], strict=True)]
    mark = time.perf_counter()
    for i in order[WARM:]:
        d.batch(loader[i], cap)
    torch.cuda.synchronize()
    assembly = (time.perf_counter() - mark) * 1000 / STEADY
    grad = torch.stack(norms)
    indices = order[WARM:]
    graphs = int(lengths[indices].sum())
    atoms = int(used[indices, 0].sum())
    report = dict(
        group=group,
        capacity=capacity,
        step_ms=describe(torch.tensor(ms)),
        batch_ms=assembly,
        loss=describe(torch.stack(losses)),
        grad=describe(grad),
        clip_fraction=float((grad > CLIP).double().mean()),
        peak_bytes=peak,
        reserved_bytes=reserved,
        seconds=end - begin,
        molecules_per_second=graphs / (end - begin),
        atoms_per_second=atoms / (end - begin),
        fill=atoms / (STEADY * capacity),
        measuring_steps=STEADY,
        warmup=WARM,
        device=sampler.report(begin, end),
    )
    print(
        "capacity",
        group,
        capacity,
        round(report["molecules_per_second"]),
        round(peak / 2**30, 3),
        "GiB",
        round(report["step_ms"]["mean"], 3),
        "ms",
        flush=True,
    )
    return report


def choose(rows, memory):
    candidates = [r for r in rows if r["group"] == "mixed" and r["peak_bytes"] <= 0.8 * memory]
    if len(candidates) < 2:
        raise ValueError("No A100 batch comparison fits")
    best = max(r["molecules_per_second"] for r in candidates)
    eligible = [r["capacity"] for r in candidates if r["molecules_per_second"] >= 0.94 * best]
    return min(eligible)


def sweep(d, parents, folder, sampler):
    total = torch.cuda.get_device_properties(0).total_memory
    rows = []
    sample = np.random.default_rng(SEED).permutation(d.train)[:131072]
    for cap in CAPS:
        # Do not probe a shape that extrapolates above 90 percent of HBM.
        if (
            len(rows) >= 2
            and rows[-1]["peak_bytes"] + 1.1 * 2 * (rows[-1]["peak_bytes"] - rows[-2]["peak_bytes"])
            > 0.90 * total
        ):
            break
        rows.append(cell(d, parents, sample, cap, "mixed", sampler))
        save_json(rows, folder / "performance.json")
    cap = choose(rows, total)
    ranked = d.train[np.argsort(d.sizes[d.train, 0], kind="stable")]
    middle = len(ranked) // 2
    for name, ids in (
        ("small", ranked[:8192]),
        ("median", ranked[middle : middle + 8192]),
        ("large", ranked[-8192:]),
    ):
        rows.append(cell(d, parents, ids, cap, name, sampler))
        save_json(rows, folder / "performance.json")
    return cap


def sizing(folder, total, cap):
    rows = read_json(folder / "performance.json")
    if choose(rows, total) != cap:
        raise ValueError("Batch decision changed")
    relevant = [r for r in rows if r["capacity"] == cap]
    if [r["group"] for r in relevant] != ["mixed", "small", "median", "large"]:
        raise ValueError("Missing size bucket")
    for r in relevant:
        if (
            not r["peak_bytes"] <= total * 0.8
            or r["batch_ms"] >= 0.25 * r["step_ms"]["mean"]
            or r["measuring_steps"] != STEADY
            or not r["molecules_per_second"] > 0
            or not 0 < r["fill"] <= 1
            or not math.isfinite(r["grad"]["max"])
        ):
            raise ValueError("Invalid sizing or headroom")
    estimate = COUNT * 8 / relevant[0]["molecules_per_second"]
    if estimate > 10.5 * 3600:
        raise ValueError("Estimate outside the single-job budget")
    return round(estimate, 2)


def identify(cfg, root, cap):
    verify = read_json(root / "resident/verified.json")
    return dict(
        cfg,
        batch=dict(atom_cap=cap, bond_cap=cap * 9 // 8, molecule_cap=cap // 16),
        steps_by_epoch=verify["epochs"][str(cap)],
    )


def calibrate(root, d, parents, base, folder, samples):
    folder.mkdir(parents=True, exist_ok=False)
    audit = audit_dataset(root)
    save_json(audit, folder / "data-audit.json")
    net, w = fresh(parents, d.device)
    if (
        sum(v.numel() for v in net.parameters()) != base["parameters"]
        or sum(v.numel() for v in net.trainable()) != base["trainable"]
    ):
        raise ValueError("Unexpected parameter budget")
    checked = parity(net, d, w, LR, CLIP)
    save_json(checked, folder / "parity.json")
    print("parity", checked["graphs"], checked["breaks"], flush=True)
    del net, w
    report = tiny(d, parents)
    save_json(report, folder / "overfit.json")
    learnability(report)
    cap = sweep(d, parents, folder, samples)
    cfg = identify(base, root, cap)
    save_json(cfg, folder / "config.json")
    key = fingerprint(cfg)
    seconds = sizing(folder, cfg["device_bytes"], cap)
    print("selected", cap, key, "seconds", seconds, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    run = Run(d, parents, cfg, folder / "smoke", samples, smoke=True)
    run.fit()
    save_json(
        dict(pid=os.getpid(), checkpoint=sha(run.last), key=key), folder / "resume_point.json"
    )


def check_smoke(folder, cfg):
    log = read_json_lines(folder / "smoke/metrics.jsonl")
    if [r["step"] for r in log] != [0, SMOKE, 2 * SMOKE]:
        raise ValueError("Unexpected smoke lengths")
    if log[-1]["score"] >= log[0]["score"] or log[-1]["probe_loss"] >= log[0]["probe_loss"]:
        raise ValueError("Smoke did not improve both training and validation")
    if any(
        r["drift"] > 1e-10
        or r["min_valence"] <= 0
        or r.get("peak_bytes", 0) > 0.8 * cfg["device_bytes"]
        for r in log
    ):
        raise ValueError("Smoke physical or headroom error")
    recovered = read_json(folder / "smoke/restored.json")
    if recovered["step"] != SMOKE or recovered["max_error"] > 1e-9:
        raise ValueError("Resume drift")
    return log


def validate_files(cfg, folder):
    if read_json(folder / "config.json") != cfg:
        raise ValueError("Incompatible configuration")
    learnability(read_json(folder / "overfit.json"))
    checked = read_json(folder / "parity.json")
    if len(checked["comparisons"]) != 4 or checked["graphs"] != 1 or checked["breaks"] != 0:
        raise ValueError("Incomplete parity coverage")
    return sizing(folder, cfg["device_bytes"], cfg["batch"]["atom_cap"])


def signed(cfg, folder):
    require_go(cfg, folder)
    estimate = validate_files(cfg, folder)
    check_smoke(folder, cfg)
    report = read_json(folder / "signoff.json")
    if (
        report["scope"] != "b8m"
        or report["training"] != TRAINING
        or report["device_bytes"] != cfg["device_bytes"]
        or report["estimate_seconds"] != estimate
        or set(report["evidence"]) != set(EVIDENCE)
        or report["expected_steps"] != sum(cfg["steps_by_epoch"])
    ):
        raise ValueError("Unsigned Medium configuration")


def recover(d, parents, cfg, folder, samples):
    key = fingerprint(cfg)
    point = read_json(folder / "resume_point.json")
    if (
        point["pid"] == os.getpid()
        or point["key"] != key
        or point["checkpoint"] != sha(folder / "smoke/last.pt")
    ):
        raise ValueError("Expected an independent, unmodified checkpoint")
    estimate = validate_files(cfg, folder)
    run = Run(d, parents, cfg, folder / "smoke", samples, smoke=True)
    run.fit(resume=True)
    log = check_smoke(folder, cfg)
    interrupted = run.last.with_suffix(".tmp")
    interrupted.write_bytes(b"incomplete")
    ck = load_weights(run.last, "cpu")
    if ck["history"] != log or ck["step"] != 2 * SMOKE:
        raise ValueError("Interrupted write was not isolated")
    interrupted.unlink()
    report = dict(
        decision="GO",
        key=key,
        scope="b8m",
        training=TRAINING,
        device_bytes=cfg["device_bytes"],
        resident_bytes=cfg["resident_bytes"],
        expected_steps=sum(cfg["steps_by_epoch"]),
        estimate_seconds=estimate,
        evidence={k: sha(folder / k) for k in EVIDENCE},
    )
    save_json(report, folder / "signoff.json")
    signed(cfg, folder)
    print("calibrated", key, cfg["batch"], estimate, METRICS, flush=True)
