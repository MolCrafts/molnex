"""Authenticate all four training epochs and the frozen B8-M parent."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from conditioned.calibration import signed
from conditioned.learn import EPOCHS, FROZEN, SCOPE, fresh, parent_weights
from conditioned.loss import METRICS, WEIGHTS
from conditioned.train_adapter import PANEL, SELECTION
from medium.fit import frozen_signature
from medium.telemetry import derive
from medium.validate_reference import checked, digest, read
from reference import VERSION
from train import fingerprint, load_weights, read_json_lines, save_json


def freeze(root, trial, job):
    base = root / "calibration" / trial
    folder = root / "runs" / trial
    cfg = read(base / "config.json")
    signed(cfg, base)
    key = fingerprint(cfg)
    review = read(base / "review.json")
    history = read_json_lines(folder / "metrics.jsonl")
    final = read(folder / "complete.json")
    header = dict(
        arm=SCOPE, parents=FROZEN, key=key, step=sum(cfg["steps_by_epoch"]), labels=VERSION
    )
    file = checked(folder / "model.pt", final["weights_sha256"])
    ck = load_weights(file, "cpu")
    job_data = read(root / "jobs" / (job + ".probe.json"))
    if (
        cfg["panel19"] != PANEL
        or cfg["selection19"] != SELECTION
        or cfg["train_count"] != 2438720
        or cfg["epochs"] != EPOCHS
        or cfg["validation_count"] != 14450
        or cfg["accelerator"] != "NVIDIA A100 80GB PCIe"
        or cfg["weights"] != dict(zip(METRICS, WEIGHTS, strict=True))
        or review["scope"] != trial
        or review["signoff"] != digest(base / "signoff.json")
        or review["decision"] != "GO"
        or review["key"] != key
        or review["gpu"] != 1
        or review["steps"] != header["step"]
        or any(ck[k] != v or final[k] != v for k, v in header.items())
        or tuple(final["metric_names"]) != METRICS
        or job_data["state"] != "FINISHED"
        or job_data["pod_phases"] != ["Deleted"]
        or not job_data["release_reported"]
        or job_data["id"] != (root / "jobs" / (job + ".job")).read_text().strip().split("#")[-1]
        or not job_data["ttl_success_minutes"] == job_data["ttl_failure_minutes"] == 1
    ):
        raise ValueError("Unverified training result or pending accelerator")
    checked(root / "probes/panel.json", PANEL)
    checked(root / "probes/selection.json", SELECTION)
    checked(root / "initial-spec.md", cfg["protocol"])
    for filename, stamp in cfg["code"].items():
        checked(root / "src" / filename, stamp)
    net, _ = fresh(parent_weights(root), "cpu")
    before = frozen_signature(net)
    net.adapter.load_state_dict(ck["weights"], strict=True)
    if (
        before != final["frozen"]
        or before != frozen_signature(net)
        or sum(a.numel() for a in net.parameters()) != cfg["parameters"]
        or sum(a.numel() for a in net.trainable()) != cfg["trainable"]
        or any(not torch.isfinite(a).all() for a in net.adapter.state_dict().values())
    ):
        raise ValueError("Unexpected adapter or parent change")
    pred = load_weights(checked(folder / "predictions.pt", final["scores_sha256"]), "cpu")
    stage = read(checked(root / "resident/manifest.json", cfg["stage"]))
    spec = stage["fields"]["held"]
    ids = np.fromfile(checked(root / "resident/held.bin", spec["sha256"]), dtype=spec["dtype"])
    np.testing.assert_array_equal(pred["indices"].numpy(), ids)
    scores = pred["scores"].numpy()
    if (
        scores.shape != (14450, len(METRICS))
        or not np.isfinite(scores).all()
        or len(history) != 1 + EPOCHS
        or [r["step"] for r in history] != [0, *np.cumsum(cfg["steps_by_epoch"])]
    ):
        raise ValueError("Incomplete history or predictions")
    for actual, expected in (
        (scores.mean(0), history[-1]["val"]),
        (scores.max(0), history[-1]["val_max"]),
        (np.quantile(scores, 0.9, axis=0), history[-1]["val_p90"]),
        (scores.mean(0), final["validation"]["val"]),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
    for r in [*history, final["train"], final["validation"]]:
        if not (
            max(r["drift"], r["tie"]) <= 1e-10
            and np.isfinite(r["val_max"]).all()
            and np.isclose(r["score"], np.dot(r["val"], WEIGHTS), rtol=0, atol=1e-10)
        ):
            raise ValueError("Charge conservation or metric failure")
    elapsed = []
    for i, r in enumerate(history[1:]):
        if (
            r["epoch"] != i + 1
            or r["seen"] != cfg["train_count"]
            or r["steps_in_window"] != cfg["steps_by_epoch"][i]
            or not r["peak_bytes"] < 0.80 * cfg["device_bytes"]
            or not 0 <= r["clip_fraction"] <= 1
            or not np.isfinite([*r["train"], r["grad_norm"]["max"]]).all()
            or r["device"]["samples"] <= 0
        ):
            raise ValueError("Epoch drift or interruption, inspect before release")
        elapsed.append(r["device"]["seconds"])
    (telemetry,) = (root / "telemetry").glob(trial + "-train-*/samples.csv")
    report = derive(telemetry, history)
    if not report["post_training"]:
        raise ValueError("Missing final replay telemetry")
    stats = dict(
        examples=cfg["train_count"] * EPOCHS,
        epochs=EPOCHS,
        seconds=sum(elapsed),
        molecules_s=cfg["train_count"] * EPOCHS / sum(elapsed),
        atoms_s=75527775 * EPOCHS / sum(elapsed),
        peak_bytes=max(r["peak_bytes"] for r in history[1:]),
        reserved_bytes=max(r["reserved_bytes"] for r in history[1:]),
        initial=history[0]["val"],
        final=history[-1]["val"],
        max_charge_drift=max(r["drift"] for r in history + [final["train"]]),
    )
    dest = root / "analysis/frozen.json"
    if dest.exists():
        raise FileExistsError(dest)
    save_json(
        dict(
            **header,
            parameters=cfg["parameters"],
            trainable=cfg["trainable"],
            source=digest(file),
            history=digest(folder / "metrics.jsonl"),
            trial=trial,
            job=job_data["id"],
            summary=stats,
            device=report,
        ),
        dest,
    )
    print(digest(file), digest(dest), stats, report["training"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--trial", default=SCOPE)
    p.add_argument("--job", default="gfit")
    a = p.parse_args()
    freeze(a.root, a.trial, a.job)
