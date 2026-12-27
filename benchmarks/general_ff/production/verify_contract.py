"""Verify the standalone B8-M-R1 architecture and pre-training evidence using stdlib."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

REVIEW = "7eba53be1d5c8bb6b711aa4a5367ab5dcc64601496fc261dc4c5c0b6e2c55725"
KEY = "84003804d4225d99325c771c21afbcf0851f2ca8aac5aed627b0f57148cf6ecb"
STRUCTURE = "6160c58b43984fc3777b2c4d15e3eeaf81d48ed7df040e3e3f2eafa8247088e7"
ACCEPTANCE = "5729fd147863908005286bb22d9834a4312b56ea897dddfe70ed3642a01eddba"


def require(valid, msg):
    if not valid:
        raise ValueError(msg)


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checked(path, expected):
    require(path.is_file() and not path.is_symlink(), "Missing or non-regular file " + path.name)
    with path.open("rb") as file:
        require(
            hashlib.file_digest(file, "sha256").hexdigest() == expected, "Different " + path.name
        )
    return path


def read(path):
    return json.loads(path.read_bytes())


def verify(root):
    folder = root / "calibration/b8mr1"
    review = read(checked(folder / "review.json", REVIEW))
    go = read(checked(folder / "signoff.json", review["signoff"]))
    require(
        review["decision"] == go["decision"] == "GO" and review["key"] == go["key"] == KEY,
        "Different calibration",
    )
    for k, h in go["evidence"].items():
        checked(folder / k, h)
    cfg = read(folder / "config.json")
    require(signature(cfg) == KEY, "Different optimizer or code")
    for k, h in cfg["code"].items():
        checked(root / "src" / k, h)
    evidence = root / "evidence"
    checked(root / "initial-spec.md", go["protocol"])
    checked(evidence / "acceptance.md", ACCEPTANCE)
    plan = read(checked(evidence / "dataset.json", go["dataset"]))
    checked(evidence / "quarantine.json", plan["quarantine"])
    arch = read(evidence / "architecture.json")
    require(
        signature(arch) == cfg["architecture"] == plan["structure"] == STRUCTURE, "Model changed"
    )
    require(
        arch["model_files"] == {k: cfg["code"][k] for k in arch["model_files"]},
        "Unverified model implementation",
    )
    count = sum(math.prod(shape) for shape, _, active in arch["state"].values() if active)
    require(
        arch["parameters"] == 37689356
        and count == arch["trainable"] == 36487430
        and arch["frozen"] == arch["parameters"] - count
        and arch["offline_only"]
        and (arch["depth"], arch["width"], arch["element_rank"]) == (8, 512, 256)
        and len(arch["elements"]) == 12,
        "Invalid architecture",
    )
    order = plan["plans"][str(review["cap"])]
    require(
        cfg["order"] == order
        and len({v["order"] for v in order}) == cfg["epochs"] == 24
        and cfg["steps_by_epoch"] == [v["steps"] for v in order] == [4615] * 24
        and cfg["total_steps"] == review["steps"] == sum(cfg["steps_by_epoch"]) == 110760
        and cfg["train_count"] == plan["train_count"] == 2438320
        and cfg["validation_count"] == plan["held_count"] == 14450
        and len(set(plan["excluded"])) == 400
        and len(plan["flagged_monitor"]) == 1
        and go["training_examples"] == cfg["train_count"] * cfg["epochs"]
        and cfg["batch"] == dict(atom_cap=16384, bond_cap=18432, molecule_cap=1024),
        "Wrong screening, batch or order",
    )
    for suffix in ("job", "log", "probe.json"):
        checked(root / ("jobs/r1cal." + suffix), review["evidence"][suffix])
    receipt = read(root / "jobs/r1cal.probe.json")
    require(
        receipt["id"] == review["calibration_job"]
        and receipt["release_reported"]
        and receipt["success"]
        and receipt["pod_phases"] == ["Deleted"]
        and receipt["ttl_success_minutes"] == receipt["ttl_failure_minutes"] == 1,
        "Resource retained",
    )
    raw = read(folder / "parity.json")
    for record in raw["comparisons"]:
        for key, v in record["errors"].items():
            limit = (
                1e-7 if key == "update" else 1e-8 if key in ("loss", "terms", "gradient") else 1e-10
            )
            require(0 <= v <= limit, "Packed disagreement on " + key)
    require(raw["breaks"] == 0 and 0 <= raw["fullgraph_error"] <= 1e-10, "Unexpected graph break")
    tiny = read(folder / "overfit.json")
    trace = tiny["trace"]
    require(
        tiny["n"] == 64
        and trace[-1]["loss"] < 0.9 * trace[0]["loss"]
        and review["tiny"] == [trace[0]["loss"], trace[-1]["loss"]],
        "Tiny-set failure",
    )
    performance = read(folder / "performance.json")
    rates = {
        r["capacity"]: r["molecules_per_second"]
        for r in performance
        if r["group"] == "mixed" and r["peak_bytes"] <= 0.8 * cfg["device_bytes"]
    }
    best = max(rates.values())
    require(
        min(cap for cap, s in rates.items() if s >= 0.94 * best) == review["cap"],
        "Wrong batch choice",
    )
    smoke = [json.loads(x) for x in (folder / "smoke/metrics.jsonl").read_text().splitlines()]
    audit = read(folder / "resume-audit.json")
    require(
        [row["step"] for row in smoke] == [0, 256, 512]
        and [row["score"] for row in smoke] == review["smoke"]
        and smoke[-1]["score"] < smoke[0]["score"]
        and audit["step"] == 512
        and audit["process_changed"]
        and audit["truncated_ignored"]
        and audit["prefix"] == read(folder / "resume_point.json")["checkpoint"],
        "Recovery verification failed",
    )
    return dict(
        decision="GO",
        key=KEY,
        architecture=STRUCTURE,
        parameters=arch["parameters"],
        trainable=count,
        files=len(cfg["code"]),
        epochs=cfg["epochs"],
        steps=cfg["total_steps"],
        accelerator=review["accelerator"],
        atom_cap=review["cap"],
        smoke=review["smoke"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    print(json.dumps(verify(p.parse_args().root), indent=2))
