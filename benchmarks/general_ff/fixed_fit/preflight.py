"""Short overfits, capacity and size sweeps, reporting, interruption and restart."""

from __future__ import annotations

import gc

import numpy as np
import torch

from fixed_fit.contract import (
    BENCHMARK_STEPS,
    BUCKETS,
    RESUME,
    SMOKE,
    digest,
    read,
    require,
    save,
    tiny_steps,
)
from fixed_fit.parity import error, explain, parity
from fixed_fit.solver import compiled, initial, schedule
from fixed_fit.trainer import Runner, checkpoint, inspect, restore, sync


def tiny(data, capacity, fn, case):
    model = data.model
    ids = data.tiny_ids(case)
    require(len(ids) > 0 and np.isin(ids, data.fit).all(), "Non-fitting mini-set")
    fixed, batch = data.tiny_batch(case, ids, capacity)
    state = initial(model, data.device)
    records = []
    for lr in schedule(model, tiny_steps(model), data.device):
        state, log = fn(state, fixed, batch, lr)
        records.append(log)
    summary = inspect(model, state, records, data)
    values = torch.stack(records).cpu().numpy()[:, 1:-2]
    init = values[0]
    last = values[-16:].mean(0)
    limit = np.array(model.LIMITS[case])
    active = limit > 0
    require(
        init.shape == limit.shape and np.all(init[active] > 0) and np.all(values[:, ~active] == 0),
        "No tiny-set signal",
    )
    ratio = np.divide(last, init, out=np.zeros_like(last), where=active)
    report = dict(
        summary, ids=ids.tolist(), initial=init.tolist(), last16=last.tolist(), ratio=ratio.tolist()
    )
    print("overfit", case, init.tolist(), last.tolist(), ratio.tolist(), flush=True)
    require((ratio[active] < limit[active]).all(), "Tiny set failed")
    return report


def trial(data, cap, ops):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = data.model
    plans, c = data.plan(cap)
    layout = data.layout(plans, c)
    fn, evaluate = ops
    begin = sync()
    checks = parity(data, c, ops)
    packed = data.pack(plans["fit"][0], c, steps=len(plans["fit"]))
    state = initial(model, "cuda")
    sample = evaluate(state[0], data.fixed, packed)
    checks["whole"] = error(sample, model.predict(state[0], data.fixed, packed))
    checks["maximum"] = float(sample.abs().max())
    require(checks["whole"] < model.TOL and torch.isfinite(sample).all(), "Invalid prediction")
    print("parity", cap, checks, flush=True)
    setup = sync() - begin
    buckets = {}
    each = BENCHMARK_STEPS // 3
    lrs = schedule(model, 8 + 3 * each, "cuda")
    for key in BUCKETS:
        ids = plans[key][:4]
        t = sync()
        batches = [data.pack(a, c, steps=len(plans[key])) for a in ids]
        upload = sync() - t
        state = initial(model, "cuda")
        logs = []
        for k in range(8):
            state, _ = fn(state, data.fixed, batches[k % len(ids)], lrs[k])
        times = []
        for j in range(3):
            start = sync()
            for k in range(each):
                state, out = fn(state, data.fixed, batches[k % len(ids)], lrs[k + 8 + j * each])
                logs.append(out)
            times.append(sync() - start)
        summary = inspect(model, state, logs, data)
        units = sum(int(data.counts[ids[k % len(ids)]].sum()) for k in range(each))
        frames = sum(len(ids[k % len(ids)]) for k in range(each))
        seconds = float(np.median(times))
        require(min(times) > 0 and np.isfinite(times).all(), "Invalid timer")
        buckets[key] = dict(
            seconds=times,
            step_ms=1.0e3 * seconds / each,
            units_s=units / seconds,
            frames_s=frames / seconds,
            upload_s=upload,
            training=summary,
        )
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()
    require(free > 0.20 * total and reserved < 0.80 * total, "No HBM margin")
    print(
        "speed",
        cap,
        [(k, round(v["step_ms"], 3), round(v["units_s"] / 1.0e6, 3)) for k, v in buckets.items()],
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


def choose(model, rows):
    speed = [item["buckets"]["fit"]["units_s"] for item in rows]
    return min(k for k, t in zip(model.CAPS, speed, strict=True) if t >= 0.93 * max(speed))


def calibrate(root, env, data):
    model = data.model
    ev = root / "evidence"
    ops = compiled(model)
    plans, c = data.plan(model.CAPS[0])
    graph = explain(data, data.pack(plans["fit"][0], c, steps=len(plans["fit"])))
    print(graph, flush=True)
    started = sync()
    rows = []
    for cap in model.CAPS:
        rows.append(trial(data, cap, ops))
        save(ev / f"trial-{cap}.json", rows[-1])
    chosen = choose(model, rows)
    runner = Runner(root, env, chosen, data, ops)
    plans, capacity = data.plan(chosen)
    require(runner.layout == data.layout(plans, capacity), "Changed capacity or layout")
    print("selected", chosen, flush=True)
    overfit = {k: tiny(data, capacity, ops[0], k) for k in model.LIMITS}
    start = runner.beginning()
    v0 = runner.scores(start["state"][0])
    run, first = runner.train(start, RESUME)
    snap = ev / "smoke.pt"
    saved = checkpoint(snap, run)
    final, last = runner.train(run, SMOKE)
    expected = checkpoint(ev / "expected.pt", final)
    # A truncated later write must not mask the intact snapshot.
    partial = ev / "smoke.pt.new"
    partial.write_bytes(snap.read_bytes()[:41])
    rejected = False
    try:
        restore(partial, saved, runner.key, env, model)
    except ValueError as exc:
        rejected = "mismatch" in str(exc)
    require(rejected, "Accepted truncated checkpoint")
    free, total = torch.cuda.mem_get_info()
    print(
        "calibration",
        save(
            ev / "calibration.json",
            dict(
                key=runner.key,
                config=runner.cfg,
                explain=graph,
                trials=rows,
                tiny=overfit,
                initial=v0,
                smoke=[first, last],
                saved=saved,
                expected=expected,
                rejected_partial=rejected,
                seconds=sync() - started,
                max_bytes=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                free=free,
                total=total,
            ),
        ),
        flush=True,
    )


def recover(root, env, data):
    ev = root / "evidence"
    h = read(ev / "calibration.json")
    model = data.model
    runner = Runner(root, env, h["config"]["capacity"], data)
    require(runner.key == h["key"] and h["config"] == runner.cfg, "Restart mismatch")
    snap = restore(ev / "smoke.pt", h["saved"], runner.key, env, model)
    ref = restore(ev / "expected.pt", h["expected"], runner.key, env, model)
    require((snap["step"], ref["step"]) == (RESUME, SMOKE), "Resume range")
    final, report = runner.train(snap, SMOKE)
    delta = max(error(a, b) for a, b in zip(final["state"], ref["state"], strict=True))
    scores = max(
        abs(report["validation"][k]["score"] - h["smoke"][-1]["validation"][k]["score"])
        for k in model.ARMS
    )
    require(0 <= max(delta, scores) < model.TOL, "Resume changed results")
    print(
        "recovery",
        save(
            ev / "recovery.json",
            dict(
                key=runner.key,
                calibration=digest(ev / "calibration.json"),
                start=RESUME,
                stop=SMOKE,
                optimizer_state_error=delta,
                score_error=scores,
                report=report,
            ),
        ),
        flush=True,
    )
