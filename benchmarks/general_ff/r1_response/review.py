"""Recheck the signed CPU and one-device measurements before the full response fit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from response_core import CAP, R1_ARM
from response_fit import STEPS, key
from response_gate import R1, evidence, require_go
from tensor_source import digest, load

from r1_gate import readiness, require, sources


def completed(root, tag, stamp):
    status = load(root / "jobs" / (tag + ".final.json"), stamp)
    require(
        status["state"] == "FINISHED"
        and status["success"]
        and status["release_reported"]
        and status["pod_phases"] == ["Deleted"]
        and status["ttl_success_minutes"] == status["ttl_failure_minutes"] == 1
        and status["name"] == "mnx83-" + tag,
        "Missing success or resource release",
    )
    return status


def exclusive(path, value):
    import json

    with path.open("x") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        )
    return digest(path)


def review(root, features, proof, job, rationale):
    old = readiness(root, proof, features)
    folder = root / "calibration" / R1_ARM
    cfg = load(folder / "config.json")
    k = key(cfg)
    require(
        cfg["experiment"] == "qm7b-r1-response-v1"
        and cfg["arm"] == R1_ARM
        and cfg["capacity"] == CAP
        and cfg["steps"] == STEPS
        and cfg["features"] == 512
        and cfg["readiness"] == proof
        and cfg["parent"] == R1
        and cfg["code"] == sources()
        and cfg["data"]["features"] == features
        and "A100 80GB PCIe" in cfg["hardware"],
        "Wrong calibration context",
    )
    for name, stamp in cfg["code"].items():
        require(digest(root / "src" / name) == stamp, "Staged code changed")
    report = load(folder / "signoff.json")
    checks = load(folder / "checks.json")
    require(
        report["decision"] == "GO"
        and report["key"] == k
        and report["parent"] == R1
        and report["arm"] == R1_ARM
        and report["evidence"] == evidence(cfg, folder)
        and checks["audit"] == old["audit"]
        and checks["compile"] == old["compiler"],
        "Calibration verification failed",
    )
    for m in ("count", "loss", "fro_per_atom", "iso_mae"):
        np.testing.assert_allclose(checks["initial"][m], old["initial"][m], atol=1e-10, rtol=1e-10)
    rates = load(folder / "performance.json")
    peak = max(r["peak"] for r in rates)
    ep = next(r for r in rates if r["cap"] == CAP and r["bucket"] == "epoch")
    require(
        ep["steps"] == 44 and ep["actual_count"] == 4235 and ep["actual_atoms"] == 64014,
        "Epoch load",
    )
    status = completed(root, "cal1", job)
    memo = dict(
        key=k,
        job=job,
        job_id=status["id"],
        peak=peak,
        capacity=CAP,
        signoff=digest(folder / "signoff.json"),
        readiness=proof,
        epoch=ep,
        compiler=checks["compile"],
        features=features,
    )
    print(memo)
    if rationale:
        path = folder / "review.json"
        require(rationale.strip(), "Missing manual review")
        h = exclusive(path, dict(verdict="GO", rationale=rationale, **memo))
        require_go(cfg, folder)
        print(exclusive(root / "evidence/approval.json", dict(decision="GO", review=h, **memo)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for name in ("features", "proof", "job"):
        p.add_argument(name)
    p.add_argument("--rationale")
    review(**vars(p.parse_args()))
