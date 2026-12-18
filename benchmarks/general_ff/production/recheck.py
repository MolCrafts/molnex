"""Independently replay the public numerical evidence using Python 3.11+ and NumPy 2."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from medium.telemetry import derive
from production.account import JOBS
from production.decomposition import analyze
from production.render import documents
from production.review_data import ENGINE, results
from production.statistics_r1 import summarize
from production.verify_contract import KEY, REVIEW, checked, read, require, verify


def same(a, b):
    """No relative tolerance for identity fields, including booleans and counts."""
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), "Result keys changed")
        for k, v in a.items():
            same(v, b[k])
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), "Array size changed")
        for v, w in zip(a, b, strict=True):
            same(v, w)
    elif type(a) is float:
        require(
            type(b) in (float, int)
            and math.isfinite(a)
            and math.isclose(a, b, rel_tol=5e-12, abs_tol=1e-12),
            "Numeric disagreement",
        )
    else:
        require(type(a) is type(b) and a == b, "Identity field changed")


def crosscheck(summary, reference):
    same({k: summary[k] for k in reference}, reference)


def train(root):
    verify(root)
    cfg = read(root / "calibration/b8mr1/config.json")
    f = read(root / "analysis/frozen.json")
    run = root / "runs/b8mr1"
    trace = checked(run / "metrics.jsonl", f["history"])
    complete = read(checked(run / "complete.json", f["header"]))
    terminal = read(run / "terminal.json")
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    require(
        len(rows) == 25
        and f["review"] == REVIEW
        and rows[0]["step"] == 0
        and complete["metric_names"] == list(cfg["weights"])
        and terminal["key"] == f["key"] == complete["key"] == KEY
        and terminal["weights"] == f["source"] == complete["weights_sha256"]
        and terminal["trace"] == f["history"] == f["replay"]["history"]
        and terminal["criterion"] == "pre-registered terminal step"
        and terminal["step"] == complete["step"] == f["replay"]["step"] == 110760
        and terminal["total_molecules"] == 58519680
        and terminal["final"] == rows[-1]["score"]
        and f["replay"]["terminal_verified"]
        and f["replay"]["complete_epochs"] == 24
        and f["replay"]["optimizer_tensors"] == 112
        and complete["frozen"] == read(root / "evidence/architecture.json")["static"],
        "Terminal checkpoint mismatch",
    )
    same(
        terminal["best_monitor"],
        min([dict(step=r["step"], score=r["score"]) for r in rows[1:]], key=lambda r: r["score"]),
    )
    for source in [*rows, complete["validation"], complete["train"]]:
        same(source["score"], float(np.dot(list(cfg["weights"].values()), source["val"])))
        require(
            0 <= source["drift"] <= 1e-10 and source["min_valence"] > 0, "Charge drift or valence"
        )
    same(complete["validation"]["val"], rows[-1]["val"])
    same(f["stages"], dict(train=complete["train"], validation=complete["validation"]))

    def expected_lr(step):
        theta = math.pi * (step - cfg["warmup"]) / (cfg["total_steps"] - cfg["warmup"])
        return cfg["lr"] * (0.01 + 0.99 * (0.5 + 0.5 * math.cos(theta)))

    for n, r in enumerate(rows[1:], 1):
        require(
            r["epoch"] == n
            and r["step"] == 4615 * n
            and r["seen"] == 2438320
            and r["order"] == cfg["order"][n - 1]["order"]
            and r["peak_bytes"] <= 0.8 * cfg["device_bytes"],
            "Wrong epoch or order",
        )
        same(r["lr"], expected_lr(r["step"]))
    lines = trace.read_bytes().splitlines(keepends=True)
    paths = sorted((root / "analysis").glob("replay-*.json"))
    require(
        {p.name for p in paths}
        == {f"replay-{step}.json" for step in (2048, 27690, 55380, 83070, 110760)},
        "Incomplete checkpoint replay coverage",
    )
    for path in paths:
        receipt = read(path)
        count, offset = divmod(receipt["step"], 4615)
        same(receipt["lr"], expected_lr(receipt["step"]))
        if receipt["step"] == 110760:
            same(receipt, f["replay"])
        require(
            receipt["key"] == KEY
            and 0 < receipt["step"] <= 110760
            and path.name == f"replay-{receipt['step']}.json"
            and receipt["total"] == 110760
            and receipt["complete_epochs"] == count
            and receipt["position"] == offset
            and receipt["optimizer_tensors"] == 112
            and receipt["terminal_verified"] is (receipt["step"] == 110760)
            and (0 < receipt["seen"] <= 2438320 if offset else receipt["seen"] == 0)
            and hashlib.sha256(b"".join(lines[: count + 1])).hexdigest() == receipt["history"],
            "Invalid intermediate recovery evidence",
        )
    covered = []
    for k, entry in f["telemetry"].items():
        group = list(range(entry["first"], entry["last"] + 1))
        measured = derive(
            root / "telemetry" / k / "samples.csv", [rows[0]] + [rows[i] for i in group]
        )
        crosscheck(entry, measured)
        covered.extend(group)
    require(covered == list(range(1, 25)), "Missing telemetry")
    samples = [r["device"]["samples"] for r in rows[1:]]
    weights = [r["device"]["seconds"] for r in rows[1:]]
    crosscheck(
        f["training"],
        dict(
            samples=sum(samples),
            examples=58519680,
            steps=rows[-1]["step"],
            initial=rows[0]["val"],
            final=rows[-1]["val"],
            metric_names=list(cfg["weights"]),
            wall_seconds=rows[-1]["elapsed"],
            epoch_seconds=sum(weights),
            resumed_windows=sum(r["window_start"] > 0 for r in rows[1:]),
            max_gradient=max(r["grad_norm"]["max"] for r in rows[1:]),
            max_clip=max(r["clip_fraction"] for r in rows[1:]),
            drift=max(r["drift"] for r in rows[1:]),
            throughput_atoms=float(
                np.average([r["atoms_per_second"] for r in rows[1:]], weights=weights)
            ),
            peak_gib=max(r["peak_bytes"] for r in rows[1:]) / 2**30,
            throughput=float(
                np.average([r["molecules_per_second"] for r in rows[1:]], weights=weights)
            ),
            utilization=float(
                np.average(
                    [r["device"]["metrics"]["utilization.gpu"]["mean"] for r in rows[1:]],
                    weights=samples,
                )
            ),
        ),
    )
    print("Architecture, calibration, 24 epochs and raw GPU telemetry OK", flush=True)


def hardware(usage):
    gpu = cpu = qm = 0.0

    def dt(x):
        return datetime.fromisoformat(x)

    require(usage["records"].keys() == {j[1] for j in JOBS}, "Changed job inventory")
    for group, name, job, state in JOBS:
        r = usage["records"][name]
        require(
            r["id"] == job
            and r["state"] == state
            and r["name"] == "mnx22-" + name
            and r["requested_gpu"] == int(group == "jobs")
            and r["requested_cpu"] == (12 if group == "jobs" else 96)
            and r["memory_gib"] == (80 if group == "jobs" else 192)
            and dt(r["created"]) <= dt(r["started"]) <= dt(r["finish_utc"]),
            "Resource allocation changed",
        )
        require(
            r["release_reported"]
            and r["pod_phases"] == ["Deleted"]
            and r["ttl_success_minutes"] == r["ttl_failure_minutes"] == 1
            and (
                r["success"]
                and r["state"] == "FINISHED"
                or not r["success"]
                and r["state"] == "CANCELLED"
            ),
            "Unconfirmed pod removal",
        )
        duration = (dt(r["finish_utc"]) - dt(r["started"])).total_seconds()
        same(r["reservation_s"], duration)
        same(r["cpu_hours"], r["requested_cpu"] * duration / 3600)
        same(r["gpu_hours"], r["requested_gpu"] * duration / 3600)
        if r["success"]:
            require(
                dt(r["started"]) <= dt(r["end_utc"]) <= dt(r["finish_utc"]), "Invalid job interval"
            )
            same(r["retained_seconds"], (dt(r["finish_utc"]) - dt(r["end_utc"])).total_seconds())
        cpu += r["requested_cpu"] * duration / 3600
        gpu += r["requested_gpu"] * duration / 3600
        if not r["requested_gpu"]:
            qm += r["requested_cpu"] * duration / 3600
    for kind in (0, 1):
        jobs = sorted(
            (r for r in usage["records"].values() if r["requested_gpu"] == kind),
            key=lambda r: dt(r["started"]),
        )
        for a, b in zip(jobs, jobs[1:], strict=False):
            require(dt(a["finish_utc"]) <= dt(b["created"]), "Overlapping reservations")
    crosscheck(
        usage,
        dict(
            gpu_hours=gpu,
            cpu_hours=cpu,
            verification_cpu_hours=qm,
            gpu_reservations=0,
            released=len(usage["records"]),
            cancelled=sum(j[-1] == "CANCELLED" for j in JOBS),
            success=sum(j[-1] == "FINISHED" for j in JOBS),
        ),
    )


def molecular(root):
    folder = root / "analysis"
    summary = read(folder / "molecular.json")
    for key in ("controls", "selected"):
        require(
            read(folder / (key + ".json"))["tables"] == summary["tables"][key],
            "Unknown parameter table",
        )
    rows = read(checked(folder / "records.json", summary["individual"]))
    require(
        summary["references"] == "0abfecd35651951d128896f9a75dfa6b15785286f5383f953ecaf8cd418f308a",
        "Quantum ledger changed after independent verification",
    )
    data = read(checked(root / "cpu/references.json", summary["references"]))
    require(
        sum(r["points"] for r in rows) == summary["points"]
        and summary["count"] == len(rows) == 3248
        and summary["numpy_error"] == max(r["numpy_error"] for r in rows) <= 1e-9
        and summary["historical_error"] == max(r["historical_error"] for r in rows) <= 1e-9,
        "Wrong number of scores or parity error",
    )
    for name, sub, n in (("independent", "independent", 1152), ("alternate", "second", 288)):
        batch = [r for r in rows if r["subset"] == sub]
        parts = data["references"][name]
        require(
            all(19 <= r["n"] <= 34 and 11 <= r["heavy"] <= 16 for r in batch)
            and data["panels"][name] == summary["panels"][name]
            and len(batch) == len(parts) == data["stats"][name]["completed"] == n
            and {r["uid"] for r in batch} == parts.keys(),
            "Wrong QM inventory",
        )
        for r in batch:
            meta = parts[r["uid"]]
            require(
                meta["sha256"] == r["reference"]
                and meta["electron_error"] < 1e-6
                and meta["seconds"] > 0
                and meta["points"] == r["points"] > 0
                and meta["net"] == r["net"]
                and (r["homo"] > 0) == meta["positive_homo"] == r["positive_homo"]
                and (sub != "second" or r["rmsd"] >= 0.2),
                "Reference mismatch",
            )
    crosscheck(summary, summarize(rows))
    diag = read(folder / "diagnostics.json")
    extra = read(checked(folder / "diagnostic-records.json", diag["individual"]))
    crosscheck(diag, analyze(extra, rows))
    print("3,248 frames, 2,864 graphs, all paired intervals and diagnostics OK", flush=True)


def delivery(root, info, kit=None):
    for name, value in documents(info).items():
        require((root / "delivery" / name).read_bytes() == value.encode(), "Stale report " + name)
    release = read(root / "proof/release.json")
    engine = read(root / "proof/engine.json")
    require(
        engine["engine"] == ENGINE
        and len(engine["results"]) == 11
        and not release["pilot_test"]
        and release["source"] == info["source"]
        and release["manifest"] == info["manifest"]
        and release["key"] == KEY,
        "Wrong delivery",
    )
    catalog = read(root / "proof/catalogue.json")
    require(len(catalog) == 15, "Incomplete export catalogue")
    for name in catalog:
        record = read(root / "proof" / (name + ".json"))
        require(
            record["subnetwork"]["source"] == info["source"]
            and record["weight_manifest"] == info["manifest"],
            "Changed generation",
        )
        if name in engine["results"]:
            same(record["native"], engine["results"][name]["inputs"])
        else:
            require(
                record["variant"] == "charge_table" and set(record["native"]) == {"charges.in"},
                "Expected a static charge table",
            )
    if kit is not None:
        same(read(kit / "proof/release.json"), release)
        checked(kit / "src/export_system.py", release["exporter"])
        checked(kit / "weights/response.pt", release["auxiliary_response"])
        folder = kit / "weights/b8m"
        manifest = read(checked(folder / "manifest.json", info["manifest"]))
        for name, entry in manifest["files"].items():
            checked(folder / name, entry["sha256"])
        print("Medium exporter and 19 model files + separate response head OK", flush=True)
    print("Reports, reservations and native verification receipts OK", flush=True)


def verify_all(root, kit):
    train(root)
    info = results(root)
    hardware(info["hardware"])
    molecular(root)
    delivery(root, info, kit)
    print("B8-M-R1", info["source"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path.cwd())
    p.add_argument("--medium", type=Path)
    a = p.parse_args()
    verify_all(a.root, a.medium)
