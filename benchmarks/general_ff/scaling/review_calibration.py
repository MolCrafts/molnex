"""Recompute the evidence summary from a signed MolPy calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from large_data import native_inputs, verified
from native_split import COUNT
from train import fingerprint, read_json, read_json_lines, require_go, save_json
from train_scale import check_capacity


def review(root):
    folder = root / "calibration/b5all"
    settings = read_json(folder / "config.json")
    sign = read_json(folder / "signoff.json")
    require_go(settings, folder)
    for name, digest in settings["code"].items():
        verified(Path(__file__).resolve().parents[1], name, digest)
    split = native_inputs(root)
    check_capacity(folder, settings["device"])
    manifest = read_json(verified(root, "training.json", settings["training"]))
    if (
        settings["experiment"] != "b5-all-molpy"
        or settings["dtype"] != "float64"
        or settings["device"] != sign["device"]
        or sign["scope"] != "B5-all MolPy permanent electrostatics"
        or sign["training"] != settings["training"]
        or settings["train_count"] != manifest["count"]
        or settings["train_count"] != COUNT
        or split["audits"] != manifest["audits"]
    ):
        raise ValueError("Wrong run metadata")
    parity = read_json(folder / "parity.json")
    if parity["breaks"] != 0 or not all(
        np.isfinite(v) and v > 0 for v in parity["grad_norms"].values()
    ):
        raise ValueError("Missing active gradient or compiled graph")
    buckets = parity["groups"]
    maximum = {k: max(b["errors"][k] for b in buckets) for k in buckets[0]["errors"]}
    trace = read_json(folder / "overfit.json")["trace"]
    start, end = trace[0], trace[-1]
    if end["step"] != 2048 or not np.all(np.array(start["scores"]) > np.array(end["scores"])):
        raise ValueError("Tiny set")
    performance = read_json(folder / "performance.json")
    peak = max(r["peak_bytes"] for r in performance)
    if len(performance) != 6 or (sign["device"] == "cuda" and peak >= 0.8 * sign["device_bytes"]):
        raise ValueError("Size buckets or memory")
    (mixed,) = [p for p in performance if p["group"] == "mixed" and p["capacity"][0] == 4096]
    metrics = read_json_lines(folder / "smoke/metrics.jsonl")
    restored = read_json(folder / "smoke/restored.json")
    if (
        [m["step"] for m in metrics] != [0, 160, 320]
        or restored["step"] != 160
        or restored["diff"] > 1e-9
        or not np.all(np.array(metrics[0]["val"][:5]) > np.array(metrics[-1]["val"][:5]))
    ):
        raise ValueError("Resume or signal failed")
    result = dict(
        key=fingerprint(settings),
        device=settings["accelerator"],
        train_count=COUNT,
        decision=sign["decision"],
        n_gradients=len(parity["grad_norms"]),
        parity_maxima=maximum,
        breaks=parity["breaks"],
        peak_GiB=peak / 2**30 if sign["device_bytes"] else None,
        capacity_GiB=sign["device_bytes"] / 2**30 if sign["device_bytes"] else None,
        headroom=1 - peak / sign["device_bytes"] if sign["device_bytes"] else None,
        resident_GiB=sign["resident_bytes"] / 2**30,
        mixed=mixed,
        estimated_train_seconds=COUNT * settings["epochs"] / mixed["molecules_per_second"],
        tiny_loss=[start["loss"], end["loss"]],
        tiny_scores=[start["scores"], end["scores"]],
        restored=restored,
        smoke=[[m["step"], *m["val"][:3]] for m in metrics],
        last_smoke_gradient=metrics[-1]["grad_norm"],
        last_smoke_clipped=metrics[-1]["clip_fraction"],
        max_drift=max(m["drift"] for m in metrics),
        lowest_valence=min(m["valence_min"] for m in metrics),
    )
    save_json(result, folder / "review.json")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    for k, v in review(cli.parse_args().root).items():
        print(k, v)
