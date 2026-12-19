"""Fail-closed launch for the signed DES short-range solver."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from nonbonded.fit import RESUME, SMOKE, fit, manifest, setup, signature
from nonbonded.identity import digest, read, save
from nonbonded.kernel import ARMS, CAPS, TOL
from nonbonded.preflight import calibrate, recover


def require(flag, msg):
    if not flag:
        raise ValueError("No approval: " + msg)


def review(root):
    ev = root / "evidence"
    record = read(ev / "calibration.json")
    restart = read(ev / "recovery.json")
    cfg = record["config"]
    key = signature(cfg)
    require(key == record["key"] == restart["key"] and cfg["task"] == manifest(root), "protocol")
    require(
        cfg["capacity"] in CAPS and [b["cap"] for b in record["trials"]] == list(CAPS),
        "missing calibration",
    )
    require(
        all(t["graphs"] == 1 and t["breaks"] == 0 for t in record["explain"].values())
        and set(record["explain"]) == {"step", "predict"},
        "graph break",
    )
    for cell in record["trials"]:
        verify = cell["parity"]
        for k in (
            "loss",
            "forward",
            "grad",
            "dead",
            "update",
            "compiled_update",
            "compiled_loss",
            "compiled_grad",
            "directional",
            "prediction",
            "numpy",
        ):
            require(0 <= verify[k] < TOL, k)
        require(verify["finite"] and min(verify["per_head"]) > 0, "missing gradient")
        require(
            cell["free"] > 0.2 * cell["total"] and cell["reserved"] < 0.8 * cell["total"], "HBM"
        )
        for size in ("small", "mid", "large", "fit"):
            m = cell["buckets"][size]
            require(
                m["contacts_s"] > 0
                and math.isfinite(m["step_ms"])
                and m["training"]["updates"] == 48,
                "missing benchmark",
            )
        if cfg["capacity"] == cell["cap"]:
            require(cfg["layout"] == cell["layout"], "different static pack")
    verify = record["tiny"]
    require(
        verify["updates"] == 512
        and max(verify["ratio"][0]) < 0.12
        and max(verify["ratio"][1]) < 0.3,
        "tiny fit",
    )
    require(
        record["rejected_partial"] and restart["calibration"] == digest(ev / "calibration.json"),
        "unverified restart",
    )
    require(
        restart["start"] == RESUME
        and restart["stop"] == SMOKE
        and max(restart["optimizer_state_error"], restart["score_error"]) < TOL,
        "restart error",
    )
    for k in ARMS:
        require(
            record["smoke"][-1]["validation"][k]["score"] < record["initial"][k]["score"], "smoke"
        )
    files = [
        "calibration.json",
        "recovery.json",
        "smoke.pt",
        "expected.pt",
        "training.md",
        "acceptance.md",
    ] + [f"trial-{c}.json" for c in CAPS]
    roots = {k: digest(ev / k) for k in files}
    require(
        roots["smoke.pt"] == record["saved"] and roots["expected.pt"] == record["expected"],
        "snapshot",
    )
    for b in record["trials"]:
        require(read(ev / f"trial-{b['cap']}.json") == b, "modified calibration cell")
    return dict(decision="GO", config=cfg, key=key, evidence=roots)


def main(root, mode):
    if mode == "approve":
        approved = review(root)
        print(save(root / "evidence/approval.json", approved))
        return
    env = setup()
    print(mode, env, flush=True)
    if mode == "fit":
        signed = read(root / "evidence/approval.json")
        require(
            signed == review(root) and signed["config"]["environment"] == env,
            "missing exact hardware or signature",
        )
        fit(root, env, signed)
    elif mode == "calibrate":
        calibrate(root, env)
    elif mode == "recover":
        recover(root, env)
    else:
        raise ValueError("Unknown action")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("calibrate", "recover", "approve", "fit"))
    args = p.parse_args()
    main(args.root, args.mode)
