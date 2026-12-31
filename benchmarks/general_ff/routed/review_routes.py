"""Validate registrations, per-block signal and final weights before any evaluation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from large_data import COUNT, verified
from scale_report import frozen as parent_models

from packed import sha
from predict import load_model
from routed.calibrate import EVIDENCE
from routed.message import ARMS, CORE, PER_BLOCK
from routed.train_routes import PANEL, SELECTION, STEPS, TRAINING
from train import read_json, read_json_lines, require_go, save_json


def review(root, arm):
    folder = root / "calibration" / arm
    controls = read_json(folder / "config.json")
    require_go(controls, folder)
    sign = read_json(folder / "signoff.json")
    blocks = {"b7s": 1, "b7e": 12}[arm]
    if (
        set(sign["evidence"]) != set(EVIDENCE)
        or sign["scope"] != arm
        or controls["arm"] != arm
        or controls["training"] != TRAINING
        or sign["training"] != TRAINING
        or controls["route_panel"] != PANEL
        or controls["train_count"] != COUNT
        or controls["steps_by_epoch"] != STEPS
        or controls["element_blocks"] != blocks
        or controls["epochs"] != 8
        or controls["seed"] != 137
        or controls["trainable_parameters"] != blocks * PER_BLOCK
        or controls["frozen_parameters"] != CORE
        or controls["parent"] != sign["parent"]
    ):
        raise ValueError("Invalid calibration")
    verified(root, "training.json", TRAINING)
    verified(root, "probes/panel.json", PANEL)
    verified(root, "probes/selection.json", SELECTION)
    verified(root, "runs/b5all/model.pt", controls["parent"])
    for path, digest in controls["code"].items():
        verified(Path(__file__).parent.parent, path, digest)
    parity = read_json(folder / "parity.json")
    norms = np.array(list(parity["gradients"].values()))
    maxima = {
        k: max(group["errors"][k] for group in parity["groups"])
        for k in parity["groups"][0]["errors"]
    }
    if (
        norms.shape != (6, blocks)
        or not np.isfinite(norms).all()
        or norms.min() <= 0
        or parity["breaks"] != 0
        or parity["graphs"] != 1
        or parity["fullgraph_error"] > 1e-10
        or max(maxima.values()) > 1e-7
    ):
        raise ValueError("Gradient or parity failure")
    trace = read_json(folder / "overfit.json")["trace"]
    a, b = trace[0], trace[-1]
    if (
        b["step"] != 1536
        or b["loss"] >= 0.9 * a["loss"]
        or any(b["metrics"][i] >= a["metrics"][i] for i in (0, 1))
        or any(r["drift"] > 1e-10 for r in trace)
    ):
        raise ValueError("Tiny fit failure")
    run = read_json_lines(folder / "smoke/metrics.jsonl")
    restored = read_json(folder / "smoke/restored.json")
    w = np.array([0.5, 1.0, 0.5])
    if (
        [r["step"] for r in run] != [0, 160, 320]
        or max(r["drift"] for r in run) > 1e-10
        or run[0]["probe_loss"] <= run[-1]["probe_loss"]
        or np.dot(run[-1]["val"], w) >= np.dot(run[0]["val"], w)
        or restored["step"] != 160
        or restored["max_error"] > 1e-9
    ):
        raise ValueError("Restart or smoke failure")
    perf = read_json(folder / "performance.json")
    peak = max(r["peak_bytes"] for r in perf)
    if (
        [(r["group"], r["capacity"][0]) for r in perf]
        != [
            ("small", 4096),
            ("medium", 4096),
            ("large", 4096),
            ("mixed", 2048),
            ("mixed", 4096),
            ("mixed", 8192),
        ]
        or not 0 < peak < 0.8 * sign["device_bytes"]
        or not all(r["molecules_per_second"] > 0 and r["grad"]["max"] > 0 for r in perf)
    ):
        raise ValueError("Capacity test incomplete")
    timing = perf[4]
    return dict(
        arm=arm,
        key=sign["key"],
        decision=sign["decision"],
        parent=controls["parent"],
        accelerator=controls["accelerator"],
        training=TRAINING,
        blocks=blocks,
        trainable=blocks * PER_BLOCK,
        frozen=CORE,
        maxima=maxima,
        min_active_grad=float(norms.min()),
        active_gradients=norms.size,
        breaks=parity["breaks"],
        peak_GiB=peak / 2**30,
        headroom=1 - peak / sign["device_bytes"],
        step_ms=timing["step_ms"],
        molecules_second=timing["molecules_per_second"],
        estimated_seconds=8 * COUNT / timing["molecules_per_second"],
        overfit=[a, b],
        restored=restored,
        smoke=run,
    )


def frozen(root):
    models, digests = parent_models(root)
    for arm in ARMS:
        note = review(root, arm)
        verified(root, "runs/b5all/model.pt", note["parent"])
        folder = root / "runs" / arm
        info = read_json(folder / "complete.json")
        history = read_json_lines(folder / "metrics.jsonl")
        if (
            info["key"] != note["key"]
            or info["parent"] != note["parent"]
            or info["step"] != sum(STEPS)
            or len(history) != 9
            or history[0]["step"] != 0
            or any(
                r["epoch"] != i or r["seen"] != COUNT or r["step"] != sum(STEPS[:i])
                for i, r in enumerate(history[1:], 1)
            )
            or not max(info["drift"], info["train_drift"]) < 1e-10
            or not all(math.isfinite(v) for v in info["metrics"] + info["train_metrics"])
        ):
            raise ValueError("Model never completed approved training")
        np.testing.assert_allclose(info["metrics"], history[-1]["val"], atol=1e-9, rtol=0)
        path = folder / "model.pt"
        model, tag = load_model(path)
        if tag != arm or model.count != note["blocks"]:
            raise ValueError("Unexpected architecture")
        model.assert_parent(models["b5all"].state_dict())
        models[arm] = model
        digests[arm] = sha(path)
    return models, digests


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("arms", nargs="+", choices=ARMS)
    args = cli.parse_args()
    for arm in args.arms:
        result = review(args.root, arm)
        save_json(result, args.root / "calibration" / arm / "review.json")
        print(
            arm,
            result["key"],
            result["maxima"],
            result["molecules_second"],
            result["headroom"],
            flush=True,
        )
