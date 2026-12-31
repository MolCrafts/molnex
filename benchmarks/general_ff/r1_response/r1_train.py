"""Exactly one B8-M response head with a separate CPU proof and A100 approval."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from response_checks import physics, small_set
from response_core import CAP, R1_ARM, SEED, compute, initialize, plan
from response_fit import fit, key, validate, write
from response_gate import configure, require_go
from response_run import calibrate, recover
from tensor_source import digest, load

from r1_gate import SPEC, dataset, readiness, require, sources


def cpu(root, stamp):
    d, audit = dataset(root, "cpu", stamp)
    model = initialize(R1_ARM, d.device)
    block = d.to_device(plan(d.sizes, d.ids("train"), CAP, SEED))[0]
    b = d.batch(block, R1_ARM)
    graph = torch._dynamo.explain(compute)(model, b)
    compile_info = {"graphs": graph.graph_count, "breaks": graph.graph_break_count}
    require(compile_info == dict(graphs=1, breaks=0), "Response graph break")
    expected = compute(model, b)
    got = torch.compile(compute, backend="eager", fullgraph=True)(model, b)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=1e-12)
    initial = validate(model, d)
    print("initial", initial, compile_info, flush=True)
    checks = physics(d, R1_ARM)
    print("parity", max(max(v["errors"].values()) for v in checks.values()), flush=True)
    synthetic = small_set(d, R1_ARM, True)
    real = small_set(d, R1_ARM, False)
    print("tiny", synthetic["fraction"], real["fraction"], flush=True)
    dest = root / "evidence/readiness.json"
    require(not dest.exists(), "Readiness record exists")
    write(
        dict(
            spec=SPEC,
            arm=R1_ARM,
            features=stamp,
            audit=audit,
            code=sources(),
            compiler=compile_info,
            capacity=CAP,
            initial=initial,
            parity=checks,
            synthetic=synthetic,
            real=real,
            decision="GO_CALIBRATION",
        ),
        dest,
    )
    print("calibration candidate", digest(dest))


def gpu(root, action, stamp, proof, approval):
    checked = readiness(root, proof, stamp)
    d, audit = dataset(root, "cuda", stamp)
    require(audit == checked["audit"], "Different corpus")
    cfg = configure(d, audit, R1_ARM)
    cfg["readiness"] = proof
    folder = root / "calibration" / R1_ARM
    require(cfg["code"] == sources() and cfg["features"] == 512, "Configuration mismatch")
    print(action, key(cfg), cfg["hardware"], flush=True)
    if action == "calibrate":
        calibrate(d, audit, cfg, folder)
    elif action == "recover":
        recover(d, cfg, folder)
    else:
        require(action in ("fit", "resume") and bool(approval), "Signed review required")
        accept = load(root / "evidence/approval.json", approval)
        require(
            accept["signoff"] == digest(folder / "signoff.json")
            and accept["review"] == digest(folder / "review.json")
            and accept["readiness"] == proof
            and accept["key"] == key(cfg)
            and accept["decision"] == "GO",
            "Stale accelerator approval",
        )
        require_go(cfg, folder)
        dest = root / "runs" / R1_ARM
        require(
            (
                action == "resume"
                and (dest / "last.pt").is_file()
                and not (dest / "complete.json").exists()
            )
            or (action == "fit" and not dest.exists()),
            "Unexpected checkpoint",
        )
        fit(d, cfg, dest, resume=action == "resume", smoke=False)
        print("finished", digest(dest / "model.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["cpu", "calibrate", "recover", "fit", "resume"])
    p.add_argument("features")
    p.add_argument("--proof")
    p.add_argument("--approval")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.action == "cpu":
        cpu(a.root, a.features)
    else:
        require(a.proof, "CPU proof required")
        gpu(a.root, a.action, a.features, a.proof, a.approval)
