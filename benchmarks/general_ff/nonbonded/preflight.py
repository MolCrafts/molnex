"""Only bounded verification, throughput calibration, and restart tests prior to approval."""

from __future__ import annotations

import gc
import math
import time

import numpy as np
import torch

from nonbonded.fit import (
    RESUME,
    SMOKE,
    Runner,
    checkpoint,
    compiled,
    inspect,
    plan_key,
    restore,
    signature,
    validation,
)
from nonbonded.identity import digest, read, save
from nonbonded.kernel import ARMS, CAPS, TOL, predict, schedule, start
from nonbonded.oracle import accuracy_cases, error, explain, parity, test_ids
from nonbonded.packing import Samples


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def tiny(data, capacity, fn):
    ids = test_ids(data)
    batch = data.pack(ids, capacity)
    state = start("cuda")
    records = []
    for lr in schedule(512, "cuda"):
        state, log = fn(state, data.fixed, batch, lr)
        records.append(log)
    summary = inspect(state, records, data)
    vals = torch.stack(records).cpu().numpy()
    change = vals[-16:, 1:3].mean(0) / vals[0, 1:3]
    summary.update(
        geometry=ids.tolist(),
        initial=vals[0, 1:3].tolist(),
        last16=vals[-16:, 1:3].mean(0).tolist(),
        ratio=change.tolist(),
    )
    print("overfit", change.tolist(), flush=True)
    if not (change[0] < 0.12).all() or not (change[1] < 0.3).all():
        raise ValueError("Tiny-set overfit failure")
    return summary


def trial(data, cap, ops):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    plans, capacity = data.plan(cap)
    fn, evaluate = ops
    layout = data.describe(plans, capacity)
    began = sync()
    checks = parity(data, accuracy_cases(data), capacity, fn)
    ids = plans["fit"][0]
    batch = data.pack(ids, capacity)
    state = start("cuda")
    raw = evaluate(state[0], data.fixed, batch)
    y = predict(state[0], data.fixed, batch)
    checks["prediction"] = error(raw, y)
    ref = torch.as_tensor(
        np.column_stack((data.arr["rep0"][ids], data.arr["disp0"][ids])), device="cuda"
    )
    checks["numpy"] = error(raw[: len(ids), 0, :2], ref)
    checks["worst_initial"] = float(raw[: len(ids), :, 2].abs().max())
    checks["finite"] = bool(torch.isfinite(raw).all())
    setup = sync() - began
    print("compiled", cap, round(setup, 2), checks, flush=True)
    buckets = {}
    lrs = schedule(56, "cuda")
    for key in ("small", "mid", "large", "fit"):
        ids = plans[key][:4]
        start_upload = sync()
        batches = [data.pack(a, capacity) for a in ids]
        upload = sync() - start_upload
        state = start("cuda")
        cells = []
        for k in range(8):
            state, _ = fn(state, data.fixed, batches[k % len(ids)], lrs[k])
        dur = []
        each = 16
        for j in range(3):
            t = sync()
            for k in range(each):
                state, out = fn(state, data.fixed, batches[k % len(ids)], lrs[k + 8 + j * each])
                cells.append(out)
            dur.append(sync() - t)
        summary = inspect(state, cells, data)
        contacts = sum(int(data.arr["n"][ids[k % len(ids)]].sum()) for k in range(each))
        frames = sum(len(ids[k % len(ids)]) for k in range(each))
        median = float(np.median(dur))
        if min(dur) <= 0 or not np.isfinite(dur).all():
            raise ValueError("Bad timer")
        info = dict(
            seconds=dur,
            step_ms=1.0e3 * median / each,
            contacts_s=contacts / median,
            frames_s=frames / median,
            upload_s=upload,
            training=summary,
        )
        buckets[key] = info
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()
    if free < 0.20 * total or reserved > 0.80 * total:
        raise ValueError("No safety margin")
    print(
        "speed",
        cap,
        [
            (k, round(t["step_ms"], 3), round(t["contacts_s"] / 1.0e6, 2))
            for k, t in buckets.items()
        ],
        peak,
        reserved,
        flush=True,
    )
    return dict(
        cap=cap,
        buckets=buckets,
        peak=peak,
        reserved=reserved,
        free=free,
        total=total,
        layout=layout,
        parity=checks,
        initialization_s=setup,
    )


def calibrate(root, env):
    data = Samples(root, "cuda")
    evidence = root / "evidence"
    ops = compiled()
    plans, c = data.plan(CAPS[0])
    graph = explain(data, data.pack(plans["fit"][0], c))
    print(graph, flush=True)
    begin = sync()
    rows = []
    for cap in CAPS:
        rows.append(trial(data, cap, ops))
        save(evidence / f"trial-{cap}.json", rows[-1])
    speed = [item["buckets"]["fit"]["contacts_s"] for item in rows]
    selected = min(k for k, t in zip(CAPS, speed, strict=True) if t >= 0.93 * max(speed))
    print("selected", selected, flush=True)
    runner = Runner(root, env, selected, data=data, ops=ops)
    if signature(runner.layout) != plan_key(data, selected):
        raise ValueError("Packing changed")
    test = tiny(data, data.plan(selected)[1], ops[0])
    initial = runner.beginning()
    v0 = validation(data, runner.dev, runner.evaluate, initial["state"][0])
    run, h1 = runner.train(initial, RESUME)
    snap = evidence / "smoke.pt"
    saved = checkpoint(snap, run)
    final, h2 = runner.train(run, SMOKE)
    path = evidence / "expected.pt"
    finalhash = checkpoint(path, final)
    if any(h2["validation"][arm]["score"] >= v0[arm]["score"] for arm in ARMS):
        raise ValueError("Smoke validation did not improve")
    # Simulate a partially written successor and reject a corrupt copy.
    partial = evidence / "smoke.pt.new"
    partial.write_bytes(snap.read_bytes()[:41])
    rejected = False
    try:
        restore(partial, saved, runner.key, env, device="cuda")
    except ValueError as exc:
        rejected = "mismatch" in str(exc)
    if not rejected:
        raise ValueError("Accepted corrupt state")
    save(
        evidence / "calibration.json",
        dict(
            key=runner.key,
            config=runner.cfg,
            explain=graph,
            trials=rows,
            tiny=test,
            initial=v0,
            smoke=[h1, h2],
            saved=saved,
            expected=finalhash,
            rejected_partial=rejected,
            seconds=sync() - begin,
            max_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("calibrated", runner.key, flush=True)


def recover(root, env):
    ev = root / "evidence"
    h = read(ev / "calibration.json")
    runner = Runner(root, env, h["config"]["capacity"])
    if runner.key != h["key"] or h["config"] != runner.cfg:
        raise ValueError("Configuration changed")
    snap = restore(ev / "smoke.pt", h["saved"], runner.key, env, device="cuda")
    ref = restore(ev / "expected.pt", h["expected"], runner.key, env, device="cuda")
    if (snap["step"], ref["step"]) != (RESUME, SMOKE):
        raise ValueError("Unexpected resume range")
    final, record = runner.train(snap, SMOKE)
    diff = max(error(a, b) for a, b in zip(final["state"], ref["state"], strict=True))
    scored = max(
        abs(record["validation"][k]["score"] - h["smoke"][-1]["validation"][k]["score"])
        for k in ARMS
    )
    if max(diff, scored) > TOL or not math.isfinite(scored):
        raise ValueError("Resume changed validation")
    save(
        ev / "recovery.json",
        dict(
            key=runner.key,
            calibration=digest(ev / "calibration.json"),
            start=RESUME,
            stop=SMOKE,
            optimizer_state_error=diff,
            score_error=scored,
            report=record,
        ),
    )
    print("recovered", diff, scored, flush=True)
