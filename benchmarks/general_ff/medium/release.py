"""Authenticate a final Medium snapshot and account for the entire single-card run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from medium.calibrate import signed
from medium.fit import FROZEN, fresh, frozen_signature, priors
from medium.objective import METRICS, WEIGHTS
from medium.shards import HEADER, split
from medium.train_medium import PANEL, SELECTION
from medium.validate_reference import checked
from packed import sha
from reference import VERSION
from train import fingerprint, load_weights, read_json, read_json_lines, save_json


def training_summary(history, cfg):
    rows = history[1:]
    steps = cfg["steps_by_epoch"]
    if len(history) != 9 or len(steps) != 8 or history[0]["step"] != 0:
        raise ValueError("Expected all eight epochs")
    samples = []
    durations = []
    total = cfg["train_count"] * 8
    for i, r in enumerate(rows):
        t = r["device"]
        if (
            r["epoch"] != i + 1
            or r["step"] != sum(steps[: i + 1])
            or r["seen"] != cfg["train_count"]
            or not r["peak_bytes"] < 0.80 * cfg["device_bytes"]
            or r["data_bytes"] != cfg["resident_bytes"]
            or not 0 <= r["clip_fraction"] <= 1
            or not 0 <= r["drift"] < 1e-10
            or not r["min_valence"] > 0
            or t["samples"] < 1
            or not np.isfinite(r["val"] + r["train"] + [r["score"], r["lr"], r["max_charge"]]).all()
        ):
            raise ValueError("Bad training evidence at epoch " + str(i + 1))
        np.testing.assert_allclose(np.dot(r["val"], WEIGHTS), r["score"], rtol=0, atol=1e-10)
        samples.append(t["samples"])
        durations.append(t["seconds"])

    def average(key):
        return float(
            np.average([r["device"]["metrics"][key]["mean"] for r in rows], weights=samples)
        )

    return dict(
        steps=sum(steps),
        examples=total,
        wall_seconds=rows[-1]["elapsed"],
        epoch_seconds=sum(durations),
        minimum_window_steps=min(r["steps_in_window"] for r in rows),
        samples=sum(samples),
        utilization=average("utilization.gpu"),
        memory_utilization=average("utilization.memory"),
        avg_watts=average("power.draw"),
        sampled_mib=max(r["device"]["metrics"]["memory.used"]["max"] for r in rows),
        peak_gib=max(r["peak_bytes"] for r in rows) / 2**30,
        reserved_gib=max(r["reserved_bytes"] for r in rows) / 2**30,
        resident_gib=cfg["resident_bytes"] / 2**30,
        device_gib=cfg["device_bytes"] / 2**30,
        throughput=float(np.average([r["molecules_per_second"] for r in rows], weights=durations)),
        throughput_atoms=float(
            np.average([r["atoms_per_second"] for r in rows], weights=durations)
        ),
        max_clip=max(r["clip_fraction"] for r in rows),
        validation=[r["score"] for r in history],
        initial=history[0]["val"],
        final=rows[-1]["val"],
        metric_names=list(METRICS),
    )


def verify(root, trial):
    base = root / "calibration" / trial
    cfg = read_json(base / "config.json")
    signed(cfg, base)
    review = read_json(base / "review.json")
    folder = root / "runs" / trial
    control = read_json(folder / "complete.json")
    h = read_json_lines(folder / "metrics.jsonl")
    if (
        cfg["panel18"] != PANEL
        or cfg["selection18"] != SELECTION
        or cfg["train_count"] != 2438720
        or cfg["validation_count"] != 14450
        or cfg["accelerator"] != "NVIDIA A100 80GB PCIe"
        or review["key"] != fingerprint(cfg)
        or review["decision"] != "GO"
        or review["gpu"] != 1
        or review["signoff"] != sha(base / "signoff.json")
        or control["key"] != review["key"]
        or control["step"] != sum(cfg["steps_by_epoch"])
        or control["arm"] != "b8m"
        or control["labels"] != VERSION
        or control["parents"] != FROZEN
        or tuple(control["metric_names"]) != tuple(METRICS)
    ):
        raise ValueError("Inconsistent training lineage")
    summary = training_summary(h, cfg)
    for name, digest in cfg["code"].items():
        checked(root / "src" / name, digest)
    source = checked(folder / "model.pt", control["weights_sha256"])
    data = load_weights(source, "cpu")
    model, _ = fresh(priors(root), "cpu")
    before = frozen_signature(model)
    model.load_state_dict(data["weights"], strict=True)
    if (
        before != control["frozen"]
        or before != frozen_signature(model)
        or any(data[k] != control[k] for k in HEADER)
        or sum(x.numel() for x in model.parameters()) != cfg["parameters"]
        or sum(x.numel() for x in model.trainable()) != cfg["trainable"]
        or not all(torch.isfinite(v).all() for v in model.state_dict().values())
    ):
        raise ValueError("Invalid weights")
    for part in ("validation", "train"):
        r = control[part]
        if not (
            0 <= r["drift"] < 1e-10
            and r["min_valence"] > 0
            and np.isfinite(r["val"] + r["val_max"]).all()
        ):
            raise ValueError(part)
    pred = load_weights(checked(folder / "predictions.pt", control["scores_sha256"]), "cpu")
    field = read_json(checked(root / "resident/manifest.json", cfg["stage"]))["fields"]["held"]
    held = np.fromfile(checked(root / "resident/held.bin", field["sha256"]), dtype=field["dtype"])
    if pred["scores"].shape != (14450, len(METRICS)) or len(np.unique(held)) != 14450:
        raise ValueError("Wrong validation score dimensions")
    np.testing.assert_array_equal(held, pred["indices"].numpy())
    values = pred["scores"].numpy()
    for k, v in (
        ("val", values.mean(0)),
        ("val_p90", np.quantile(values, 0.9, axis=0)),
        ("val_max", values.max(0)),
    ):
        for row in [control["validation"], h[-1]]:
            np.testing.assert_allclose(row[k], v, rtol=0, atol=1e-9)
    return dict(
        arm=control["arm"],
        trial=trial,
        labels=VERSION,
        parents=FROZEN,
        key=control["key"],
        parameters=cfg["parameters"],
        trainable=cfg["trainable"],
        source=control["weights_sha256"],
        header=sha(folder / "complete.json"),
        history=sha(folder / "metrics.jsonl"),
        review=sha(base / "review.json"),
        training=summary,
        stages=dict(train=control["train"], validation=control["validation"]),
    )


def freeze(root, trial):
    outcome = verify(root, trial)
    folder = root / "shards/b8m"
    if not folder.exists():
        split(root / "runs" / trial / "model.pt", folder)
    stamp = sha(folder / "manifest.json")
    if (
        read_json(folder / "manifest.json")["source"] != outcome["source"]
        or stamp != (folder / "manifest.sha256").read_text().split()[0]
    ):
        raise ValueError("Stale package")
    outcome.update(manifest=stamp)
    output = root / "analysis/frozen.json"
    output.parent.mkdir(exist_ok=True)
    if output.exists() and outcome != read_json(output):
        raise ValueError("Attempt to change the frozen model")
    save_json(outcome, output)
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial")
    args = parser.parse_args()
    torch.set_num_threads(2)
    record = freeze(args.root, args.trial)
    print("frozen", record["source"], record["manifest"])
    stats = record["training"]
    print(stats)
