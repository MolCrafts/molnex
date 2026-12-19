"""Authenticate a monitor trace and export only the registered final R1 checkpoint."""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from medium.fit import FROZEN, LR, rate
from medium.objective import METRICS, WEIGHTS
from medium.shards import HEADER, load, split
from medium.telemetry import derive
from medium.validate_reference import checked, digest, read
from production.control import PLAN, STRUCTURE, release
from production.freeze import ACTIVE, EPOCHS, HELD, ORIGINAL, TRIAL
from production.replay import partitions, review_copy
from reference import ELEMENTS, VERSION
from train import fingerprint, load_weights, read_json_lines, save_json


def validate_metrics(row):
    vectors = np.asarray([row[k] for k in ("val", "val_p90", "val_max")], dtype=float)
    if not (
        vectors.shape == (3, len(METRICS))
        and np.isfinite(vectors).all()
        and vectors.min() >= 0
        and np.all(vectors[:2] <= vectors[2] + 1e-10)
        and 0 <= row["drift"] < 1e-10
        and 0 < row["min_valence"] < math.inf
        and 0 <= row["max_charge"] < math.inf
        and math.isfinite(row["mean_batch_objective"])
        and math.isclose(float(vectors[0] @ WEIGHTS), row["score"], abs_tol=1e-10, rel_tol=0)
    ):
        raise ValueError("Nonfinite or inconsistent monitor output")


def summary(trace, cfg, *, terminal=True):
    events = trace[1:]
    counts = cfg["steps_by_epoch"]
    if (
        len(counts) != EPOCHS
        or trace[0]["step"] != 0
        or not 1 <= len(events) <= EPOCHS
        or (terminal and len(events) != EPOCHS)
        or sum(counts) != cfg["total_steps"]
        or cfg["train_count"] != ACTIVE
        or cfg["validation_count"] != HELD
    ):
        raise ValueError("Wrong number of epochs, records or steps")
    validate_metrics(trace[0])
    last = 0.0
    for i, r in enumerate(events):
        validate_metrics(r)
        k = sum(counts[: i + 1])
        device = r["device"]
        gn = r["grad_norm"]
        if not (
            r["epoch"] == i + 1
            and r["step"] == k
            and r["seen"] == ACTIVE
            and r["order"] == cfg["order"][i]["order"]
            and r["data_bytes"] == cfg["resident_bytes"]
            and r["peak_bytes"] <= cfg["device_bytes"] * 0.8
            and r["data_bytes"] <= r["peak_bytes"] <= r["reserved_bytes"]
            and 0 <= r["window_start"] < counts[i]
            and r["window_start"] + r["steps_in_window"] == counts[i]
            and math.isclose(r["lr"], LR * rate(k, cfg["total_steps"]), rel_tol=1e-12)
            and 0 <= r["clip_fraction"] <= 1
            and 0 <= gn["p50"] <= gn["p95"] <= gn["max"] < math.inf
            and 0 < gn["mean"] <= gn["max"]
            and len(r["train"]) == len(WEIGHTS)
            and np.isfinite(r["train"]).all()
            and min(r["train"]) >= 0
            and r["elapsed"] > last
            and 0 < r["molecules_per_second"] < math.inf
            and 0 < r["atoms_per_second"] < math.inf
            and device["samples"] > 0
            and device["seconds"] > 0
            and math.isclose(device["end"] - device["start"], device["seconds"], abs_tol=1e-5)
            and 0 <= device["metrics"]["utilization.gpu"]["mean"] <= 100
        ):
            raise ValueError("Invalid training evidence for epoch " + str(i + 1))
        if r["window_start"] == 0 and not math.isclose(
            r["molecules_per_second"] * device["seconds"], ACTIVE, abs_tol=1e-6
        ):
            raise ValueError("Wrong throughput denominator")
        last = r["elapsed"]
    weights = [r["device"]["samples"] for r in events]
    duration = [r["device"]["seconds"] for r in events]

    def mean(key):
        return float(
            np.average([x["device"]["metrics"][key]["mean"] for x in events], weights=weights)
        )

    return dict(
        epochs=len(events),
        steps=events[-1]["step"],
        examples=ACTIVE * len(events),
        validation=[r["score"] for r in trace],
        initial=trace[0]["val"],
        final=events[-1]["val"],
        metric_names=list(METRICS),
        samples=sum(weights),
        wall_seconds=last,
        epoch_seconds=sum(duration),
        resumed_windows=sum(x["window_start"] > 0 for x in events),
        utilization=mean("utilization.gpu"),
        memory_utilization=mean("utilization.memory"),
        avg_watts=mean("power.draw"),
        sampled_mib=max(r["device"]["metrics"]["memory.used"]["max"] for r in events),
        peak_gib=max(r["peak_bytes"] for r in events) / 2**30,
        reserved_gib=max(r["reserved_bytes"] for r in events) / 2**30,
        resident_gib=cfg["resident_bytes"] / 2**30,
        device_gib=cfg["device_bytes"] / 2**30,
        throughput=float(np.average([r["molecules_per_second"] for r in events], weights=duration)),
        throughput_atoms=float(
            np.average([r["atoms_per_second"] for r in events], weights=duration)
        ),
        max_gradient=max(r["grad_norm"]["max"] for r in events),
        max_clip=max(r["clip_fraction"] for r in events),
        drift=max(r["drift"] for r in events),
    )


def telemetry(root, trace, live):
    files = sorted((root / "telemetry").glob(TRIAL + "-train-*/samples.csv"))
    files += sorted((root / "telemetry").glob(TRIAL + "-resume-*/samples.csv"))
    if not files:
        raise ValueError("No accelerator trace")
    entries = {}
    done = []
    for path in files:
        content = path.read_bytes()
        raw = content[: content.rfind(b"\n") + 1] if live else content
        lines = raw.splitlines()
        if len(lines) < 2:
            raise ValueError("Trace has no data")
        start, stop = [float(s.split(b",")[0]) for s in (lines[1], lines[-1])]
        matched = [row for row in trace[1:] if start <= row["device"]["start"] <= stop]
        if not matched:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "samples.csv"
            file.write_bytes(raw)
            audit = derive(file, [trace[0], *matched])
        done.extend(r["epoch"] for r in matched)
        entries[path.parent.name] = dict(
            first=matched[0]["epoch"], last=matched[-1]["epoch"], **audit
        )
    if done != list(range(1, len(trace))):
        raise ValueError("Device sampling does not cover every epoch once")
    return entries


def monitor(root, *, live=True):
    cfgbase = root / "calibration" / TRIAL
    review = release(root, "r1cal")
    cfg = read(cfgbase / "config.json")
    if (
        review["key"] != fingerprint(cfg)
        or cfg["total_steps"] != 110760
        or review["gpu"] != 1
        or cfg["accelerator"] != "NVIDIA A100 80GB PCIe"
        or cfg["dataset"] != PLAN
        or cfg["architecture"] != STRUCTURE
    ):
        raise ValueError("Unregistered hardware or schedule")
    history = read_json_lines(root / "runs" / TRIAL / "metrics.jsonl")
    stats = summary(history, cfg, terminal=not live)
    raw = telemetry(root, history, live)
    return cfg, history, stats, raw


def final_weights(root, cfg, history):
    folder = root / "runs" / TRIAL
    final = read(folder / "terminal.json")
    result = read(folder / "complete.json")
    best = min(history[1:], key=lambda r: r["score"])
    if (
        result["key"] != final["key"]
        or final["key"] != fingerprint(cfg)
        or final["step"] != result["step"]
        or result["step"] != cfg["total_steps"]
        or final["total_molecules"] != EPOCHS * ACTIVE
        or final["weights"] != result["weights_sha256"]
        or final["weights"] == ORIGINAL
        or final["trace"] != digest(folder / "metrics.jsonl")
        or final["criterion"] != "pre-registered terminal step"
        or final["final"] != history[-1]["score"]
        or final["best_monitor"] != dict(step=best["step"], score=best["score"])
        or result["arm"] != "b8m"
        or result["labels"] != VERSION
        or result["parents"] != FROZEN
        or tuple(result["metric_names"]) != tuple(METRICS)
    ):
        raise ValueError("Wrong final checkpoint or selection rule")
    for k, h in cfg["code"].items():
        checked(root / "src" / k, h)
    validate_metrics(result["validation"])
    validate_metrics(result["train"])
    model = load_weights(checked(folder / "model.pt", final["weights"]), "cpu")
    if (
        any(model[k] != result[k] for k in HEADER)
        or result["frozen"] != read(root / "evidence/architecture.json")["static"]
    ):
        raise ValueError("Changed model provenance")
    pred = load_weights(checked(folder / "predictions.pt", result["scores_sha256"]), "cpu")
    ids = partitions(root).held
    np.testing.assert_array_equal(pred["indices"].numpy(), ids)
    values = pred["scores"].numpy()
    if values.shape != (HELD, len(METRICS)) or not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("Invalid monitor matrix")
    for key, v in (
        ("val", values.mean(0)),
        ("val_p90", np.quantile(values, 0.90, axis=0)),
        ("val_max", values.max(0)),
    ):
        for row in (history[-1], result["validation"]):
            np.testing.assert_allclose(v, row[key], rtol=0, atol=1e-9)
    return result, model


def verify_inference(net, info, model, source, nparams):
    """Training was checked on restore. Deployed shards must have no gradients."""
    live = net.state_dict()
    expected = model["weights"]
    if (
        info["source"] != source
        or info["retained"] != nparams
        or net.training
        or any(p.requires_grad for p in net.parameters())
        or live.keys() != expected.keys()
        or not all(
            v.dtype == expected[k].dtype and torch.equal(v, expected[k]) for k, v in live.items()
        )
    ):
        raise ValueError("Reassembled full profile does not match terminal model")


def freeze(root, local):
    cfg, trace, stats, telemetry_data = monitor(root, live=False)
    folder = root / "runs" / TRIAL
    result, model = final_weights(root, cfg, trace)
    proof = review_copy(root, local, "r1cal", terminal=True)
    if proof["history"] != digest(folder / "metrics.jsonl"):
        raise ValueError("Resume history is not identical to published epochs")
    dest = root / "shards/b8m"
    if not dest.exists():
        split(folder / "model.pt", dest)
    stamp = digest(dest / "manifest.json")
    net, info = load(dest, ELEMENTS, "joint", expected_hash=stamp)
    verify_inference(net, info, model, result["weights_sha256"], cfg["parameters"])
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    status = dict(
        arm="b8m",
        trial=TRIAL,
        step=result["step"],
        key=result["key"],
        parents=FROZEN,
        parameters=cfg["parameters"],
        trainable=cfg["trainable"],
        labels=VERSION,
        source=info["source"],
        manifest=stamp,
        architecture=STRUCTURE,
        dataset=PLAN,
        header=digest(folder / "complete.json"),
        history=proof["history"],
        review=digest(root / "calibration" / TRIAL / "review.json"),
        training=stats,
        telemetry=telemetry_data,
        replay=proof,
        stages=dict(train=result["train"], validation=result["validation"]),
    )
    path = out / "frozen.json"
    if path.exists():
        if read(path) != status:
            raise ValueError("Different existing release")
    else:
        save_json(status, path)
    return status


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("local", type=Path)
    cli.add_argument("--live", action="store_true")
    a = cli.parse_args()
    torch.set_num_threads(3)
    if a.live:
        _, _, report, samples = monitor(a.root)
        print(report)
        print(samples)
    else:
        outcome = freeze(a.root, a.local)
        print("terminal", outcome["source"], outcome["manifest"])
        print(outcome["training"])
