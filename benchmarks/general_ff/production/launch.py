"""One A100. Training requires the exact calibration and an independent review."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import torch

from medium.cache import Staged
from medium.calibrate import learnability, sweep, tiny, validate_files
from medium.fit import CLIP, LR, SMOKE, fresh, priors
from medium.train_medium import inputs
from medium.verify import parity
from packed import sha
from production.control import STRUCTURE, checks, configuration, read_plan, release, signed
from production.freeze import TRIAL, architecture, screened
from production.optimize import ProductionRun
from routed.diagnose import Sampling
from train import audit_dataset, fingerprint, load_weights, read_json, read_json_lines, save_json


def bounded(d, parents, root, folder, samples):
    folder.mkdir(parents=True, exist_ok=False)
    save_json(audit_dataset(root), folder / "data-audit.json")
    net, w = fresh(parents, d.device)
    report = parity(net, d, w, LR, CLIP)
    save_json(report, folder / "parity.json")
    print("parity", report["graphs"], report["breaks"], flush=True)
    del net, w
    small = tiny(d, parents)
    save_json(small, folder / "overfit.json")
    learnability(small)
    cap = sweep(d, parents, folder, samples)
    cfg = configuration(root, cap)
    save_json(cfg, folder / "config.json")
    validate_files(cfg, folder)
    print("selected", cap, cfg["total_steps"], fingerprint(cfg), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    run = ProductionRun(d, parents, cfg, folder / "smoke", samples, smoke=True)
    run.fit()
    save_json(
        dict(key=fingerprint(cfg), pid=os.getpid(), checkpoint=sha(run.last)),
        folder / "resume_point.json",
    )


def recover(d, parents, root, folder, cfg, samples):
    record = read_json(folder / "resume_point.json")
    run = ProductionRun(d, parents, cfg, folder / "smoke", samples, smoke=True)
    if not (
        record["key"] == fingerprint(cfg)
        and os.getpid() != record["pid"]
        and record["checkpoint"] == sha(run.last)
    ):
        raise ValueError("Smoke recovery must use an independent process and unchanged prefix")
    run.fit(resume=True)
    incomplete = run.last.with_suffix(".tmp")
    with incomplete.open("xb") as f:
        f.write(b"interrupted")
    try:
        ck = load_weights(run.last, "cpu")
        if ck["step"] != 2 * SMOKE or ck["history"] != read_json_lines(run.log):
            raise ValueError("Corrupted checkpoint after interrupted write")
    finally:
        incomplete.unlink()
    save_json(
        dict(
            prefix=record["checkpoint"],
            process_changed=True,
            truncated_ignored=True,
            step=ck["step"],
            terminal=sha(run.last),
        ),
        folder / "resume-audit.json",
    )
    save_json(checks(root, folder, cfg), folder / "signoff.json")
    report = signed(root, cfg, folder)
    print("calibrated", report["key"], flush=True)


def run(root, action):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    folder = root / "calibration" / TRIAL
    previous, plan = read_plan(root)
    device = torch.device("cuda")
    live = inputs(root, device)
    comparable = {
        k: v for k, v in previous.items() if k not in ("batch", "resident_bytes", "steps_by_epoch")
    }
    actual = {
        k: v for k, v in live.items() if k not in ("batch", "resident_bytes", "steps_by_epoch")
    }
    if actual != comparable:
        changed = [k for k in set(comparable) | set(actual) if comparable.get(k) != actual.get(k)]
        raise ValueError(("Model or platform differs from frozen A100 definition", changed))
    parents = priors(root)
    model, _ = fresh(parents, "cpu")
    if fingerprint(architecture(model, previous)) != STRUCTURE:
        raise ValueError("Architecture mismatch")
    del model
    if action == "calibrate":
        if folder.exists():
            raise FileExistsError(folder)
    else:
        cfg = read_json(folder / "config.json")
        if configuration(root, cfg["batch"]["atom_cap"]) != cfg:
            raise ValueError("Wrong configuration")
        if action in ("train", "resume"):
            review = release(root, read_json(folder / "review.json")["tag"])
            print("production approved", review["key"], review["steps"], flush=True)
    path = root / "telemetry" / (TRIAL + "-" + action + "-" + str(time.time_ns()))
    path.mkdir(exist_ok=False, parents=True)
    samples = Sampling(path)
    try:
        start = time.time()
        d = Staged(root, device, previous["stage"])
        d.train = screened(d, plan)
        torch.cuda.synchronize()
        load = samples.report(start, time.time())
        load["bytes"] = torch.cuda.memory_allocated()
        save_json(load, path / "load.json")
        print(
            "loaded",
            len(d.train),
            len(d.held),
            load["seconds"],
            load["bytes"],
            live["accelerator"],
            flush=True,
        )
        if load["bytes"] != previous["resident_bytes"]:
            raise ValueError("Changed resident memory")
        if action == "calibrate":
            bounded(d, parents, root, folder, samples)
        elif action == "recover":
            recover(d, parents, root, folder, cfg, samples)
        else:
            signed(root, cfg, folder)
            work = ProductionRun(d, parents, cfg, root / "runs" / TRIAL, samples)
            work.fit(resume=action == "resume")
    finally:
        samples.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("calibrate", "recover", "train", "resume"))
    args = p.parse_args()
    run(args.root.resolve(), args.action)
