"""External read-only verification of calibration, with a separate release record."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from medium.calibrate import EVIDENCE, signed
from medium.fit import FROZEN
from medium.train_medium import FILES, ROUTING
from packed import sha
from train import fingerprint, read_json, read_json_lines, save_json


def review(root, trial, job):
    folder = root / "calibration" / trial
    cfg = read_json(folder / "config.json")
    control = read_json(folder / "signoff.json")
    signed(cfg, folder)
    launch = root / "jobs" / job
    info = read_json(launch.with_suffix(".probe.json"))
    manifest = read_json(launch.with_suffix(".yaml"))
    # The platform can record FINISHED and pod deletion without end_time.
    # In either case require the successful recovery marker and final shell command.
    log = launch.with_suffix(".log")
    lines = log.read_text().splitlines()
    if len(lines) < 2 or not lines[-2].startswith("calibrated " + control["key"] + " "):
        raise ValueError("Missing exact signed completion marker")
    completed = dt.datetime.strptime(lines[-1], "%a %b %d %H:%M:%S UTC %Y").replace(
        tzinfo=dt.timezone.utc
    )
    if not (
        info["state"] == "FINISHED"
        and info["finish_utc"]
        and (info["success"] or info["end_utc"] is None)
        and completed <= dt.datetime.fromisoformat(info["finish_utc"])
        and info["id"] == launch.with_suffix(".job").read_text().strip().split("#")[-1]
        and info["release_reported"]
        and info["name"] == manifest["Name"]
        and info["ttl_success_minutes"] == info["ttl_failure_minutes"] == 1
        and info["pod_phases"] == ["Deleted"]
        and manifest["HeadSpec"]["Resources"]["Gpu"] == 1
    ):
        raise ValueError("Unverified calibration or outstanding allocation")
    for path in (root / "src/medium" / x for x in FILES):
        if sha(path) != cfg["code"]["medium/" + path.name]:
            raise ValueError(path)
    for path in (root / "src/routed" / x for x in ROUTING):
        if sha(path) != cfg["code"]["routed/" + path.name]:
            raise ValueError(path)
    for name, digest in cfg["code"].items():
        if sha(root / "src" / name) != digest:
            raise ValueError(name)
    for name, digest in FROZEN.items():
        if sha(root / "runs" / name / "model.pt") != digest:
            raise ValueError(name)
    for name in EVIDENCE:
        if sha(folder / name) != control["evidence"][name]:
            raise ValueError(name)
    if (
        sha(root / "resident/verified.json") != cfg["verification"]
        or sha(root / "resident/manifest.json") != cfg["stage"]
    ):
        raise ValueError("Staged tensor record changed")
    stats = read_json_lines(folder / "smoke/metrics.jsonl")
    perf = read_json(folder / "performance.json")
    cap = cfg["batch"]["atom_cap"]
    checks = read_json(folder / "parity.json")["comparisons"]
    terms = {k: max(r["errors"][k] for r in checks) for k in checks[0]["errors"]}
    for key, v in terms.items():
        tol = 1e-7 if key == "update" else 1e-8 if key in ("loss", "terms", "gradient") else 1e-10
        if not 0 <= v <= tol:
            raise ValueError((key, v, tol))
    stage = read_json(root / "resident/verified.json")
    rows = [r for r in perf if r["capacity"] == cap]
    peaks = [r["peak_bytes"] for r in rows + stats[1:]]
    tput = min(r["molecules_per_second"] for r in [rows[0], *stats[1:]])
    estimate = cfg["epochs"] * cfg["train_count"] / tput
    if not (
        len(rows) == 4
        and max(peaks) < 0.8 * cfg["device_bytes"]
        and cfg["steps_by_epoch"] == stage["epochs"][str(cap)]
        and cfg["epochs"] == 8
        and estimate < 10.5 * 3600
        and np.isfinite(estimate)
        and all(np.isfinite(v["val"]).all() for v in stats)
        and stats[-1]["score"] < stats[0]["score"]
        and stats[-1]["probe_loss"] < stats[0]["probe_loss"]
    ):
        raise ValueError("Insufficient headroom, speed or learning signal")
    tiny = read_json(folder / "overfit.json")["trace"]
    report = dict(
        decision="GO",
        scope=trial,
        key=fingerprint(cfg),
        gpu=1,
        accelerator=cfg["accelerator"],
        utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        seconds_estimate=estimate,
        peak_GiB=max(peaks) / 2**30,
        resident_GiB=cfg["resident_bytes"] / 2**30,
        cap=cap,
        steps=sum(cfg["steps_by_epoch"]),
        parameters=cfg["parameters"],
        trainable=cfg["trainable"],
        tiny=[v["loss"] for v in (tiny[0], tiny[-1])],
        smoke=[v["score"] for v in stats],
        errors=terms,
        probe_sha=sha(launch.with_suffix(".probe.json")),
        calibration_job=info["id"],
        log_sha=sha(log),
        completion_utc=completed.isoformat(),
        server_end_utc=info["end_utc"],
        signoff=sha(folder / "signoff.json"),
        reviewer=sha(Path(__file__)),
    )
    save_json(report, folder / "review.json")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("trial")
    p.add_argument("job")
    a = p.parse_args()
    print(json.dumps(review(a.root, a.trial, a.job), indent=2))
