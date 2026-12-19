"""Fail-closed R1 fingerprint, calibration sign-off and independent launch review."""

from __future__ import annotations

import argparse
import datetime as dt
import math
from pathlib import Path

import numpy as np

from medium.calibrate import EVIDENCE, check_smoke, validate_files
from medium.fit import FROZEN
from packed import sha
from production.freeze import ACTIVE, EPOCHS, HELD, TRIAL, frozen_base
from train import fingerprint, read_json, require_go, save_json

STRUCTURE = "6160c58b43984fc3777b2c4d15e3eeaf81d48ed7df040e3e3f2eafa8247088e7"
PLAN = "36dadc0483af35fdcf2991145fcad086e8fa586462d66e4baefed3eeacea8eff"
SCRIPT_NAMES = ("freeze.py", "control.py", "optimize.py", "launch.py")
REQUIRED = (*EVIDENCE, "resume-audit.json")
BUDGET = 10.5 * 3600


def read_plan(root):
    base = frozen_base(root)
    book = root / "evidence"
    if sha(book / "dataset.json") != PLAN:
        raise ValueError("Unrecognized training plan")
    plan = read_json(book / "dataset.json")
    structure = read_json(book / "architecture.json")
    if not (
        plan["structure"] == STRUCTURE == fingerprint(structure)
        and plan["stage"] == base["stage"]
        and plan["training"] == base["training"]
        and plan["weights"] == base["weights"]
        and plan["train_count"] == ACTIVE
        and plan["held_count"] == HELD
        and plan["source"] == sha(root / "src/production/freeze.py")
        and plan["protocol"] == sha(root / "initial-spec.md")
        and plan["quarantine"] == sha(book / "quarantine.json")
        and len(plan["excluded"]) == 400
        and len(plan["flagged_monitor"]) == 1
        and structure["parents"] == FROZEN
        and sha(book / "parent-complete.json")
        == "7a3f812836a7f0d4e360cfb0c82b58194a692ebb18b5165363fe980a17e9fff3"
    ):
        raise ValueError("Frozen protocol, architecture or split changed")
    return base, plan


def configuration(root, cap):
    base, plan = read_plan(root)
    files = {"production/" + name: sha(root / "src/production" / name) for name in SCRIPT_NAMES}
    entries = plan["plans"][str(cap)]
    if (
        type(cap) is not int
        or len(entries) != EPOCHS
        or len({row["order"] for row in entries}) != EPOCHS
    ):
        raise ValueError("Invalid epoch plan")
    return dict(
        base,
        experiment="B8-M R1",
        run=TRIAL,
        code={**base["code"], **files},
        protocol=plan["protocol"],
        dataset=PLAN,
        architecture=STRUCTURE,
        train_count=ACTIVE,
        epochs=EPOCHS,
        order=entries,
        steps_by_epoch=[v["steps"] for v in entries],
        total_steps=sum(v["steps"] for v in entries),
        batch=dict(atom_cap=cap, bond_cap=cap * 9 // 8, molecule_cap=cap // 16),
    )


def checks(root, folder, cfg):
    if configuration(root, cfg["batch"]["atom_cap"]) != cfg:
        raise ValueError("Stale training configuration")
    validate_files(cfg, folder)
    probe = read_json(folder / "parity.json")
    for item in probe["comparisons"]:
        for name, v in item["errors"].items():
            tol = (
                1e-7
                if name == "update"
                else 1e-8
                if name in ("loss", "terms", "gradient")
                else 1e-10
            )
            if not 0 <= v <= tol:
                raise ValueError(("parity", name, v))
    if (
        probe["fullgraph_error"] > 1e-10
        or not all(0 < v < math.inf for v in probe["gradients"].values())
        or not all(len(a) == 12 and min(a) > 0 for a in probe["active_elements"].values())
    ):
        raise ValueError("Invalid gradient coverage or compiled forward")
    smoke = check_smoke(folder, cfg)
    restore = read_json(folder / "resume-audit.json")
    if not (
        restore["process_changed"]
        and restore["truncated_ignored"]
        and restore["step"] == 512
        and restore["prefix"] == read_json(folder / "resume_point.json")["checkpoint"]
    ):
        raise ValueError("Bounded recovery check is incomplete")
    stats = read_json(folder / "performance.json")
    relevant = [v for v in stats if v["capacity"] == cfg["batch"]["atom_cap"]]
    stable = [*relevant, *smoke[1:]]
    peak = max(x["peak_bytes"] for x in stable)
    rate = min(x["molecules_per_second"] for x in [relevant[0], *smoke[1:]])
    seconds = ACTIVE * EPOCHS / rate
    tiny = read_json(folder / "overfit.json")
    if not (
        len(relevant) == 4
        and peak <= 0.8 * cfg["device_bytes"]
        and 0 < seconds < BUDGET
        and all(np.isfinite(x["val_max"]).all() and np.isfinite(x["val"]).all() for x in smoke)
        and all(0 <= x["clip_fraction"] < 0.20 for x in relevant)
        and all(0 <= x["clip_fraction"] < 0.05 for x in smoke[1:])
        and all(0 < x["grad_norm"]["max"] < math.inf for x in smoke[1:])
        and math.isfinite(tiny["grad"]["max"])
        and 0 <= tiny["clip_fraction"] < 0.25
        and len(tiny["trace"]) >= 8
    ):
        raise ValueError("Inadequate time, physical or gradient headroom")
    return dict(
        decision="GO",
        scope=TRIAL,
        key=fingerprint(cfg),
        protocol=cfg["protocol"],
        dataset=PLAN,
        architecture=STRUCTURE,
        expected_steps=cfg["total_steps"],
        estimate_seconds=seconds,
        peak_bytes=peak,
        training_examples=ACTIVE * EPOCHS,
        evidence={name: sha(folder / name) for name in REQUIRED},
    )


def signed(root, cfg, folder):
    require_go(cfg, folder)
    mark = read_json(folder / "signoff.json")
    if mark != checks(root, folder, cfg):
        raise ValueError("Unverified sign-off")
    return mark


def release(root, job, write=False):
    folder = root / "calibration" / TRIAL
    cfg = read_json(folder / "config.json")
    mark = signed(root, cfg, folder)
    for name, h in FROZEN.items():
        if sha(root / "runs" / name / "model.pt") != h:
            raise ValueError("Invalid starting weights")
    prefix = root / "jobs" / job
    receipt = read_json(prefix.with_suffix(".probe.json"))
    launch = read_json(prefix.with_suffix(".yaml"))
    lines = prefix.with_suffix(".log").read_text().splitlines()
    if len(lines) < 2 or lines[-2] != "calibrated " + mark["key"]:
        raise ValueError("Absent signed calibration in log")
    stamp = dt.datetime.strptime(lines[-1], "%a %b %d %H:%M:%S UTC %Y").replace(
        tzinfo=dt.timezone.utc
    )
    if not (
        receipt["state"] == "FINISHED"
        and receipt["release_reported"]
        and receipt["pod_phases"] == ["Deleted"]
        and receipt["ttl_success_minutes"] == receipt["ttl_failure_minutes"] == 1
        and receipt["id"] == prefix.with_suffix(".job").read_text().strip().split("#")[-1]
        and receipt["name"] == launch["Name"] == "mnx22-" + job
        and launch["HeadSpec"]["Resources"] == dict(Gpu=1, Cpu=12, Memory=80)
        and launch["TtlAfterSucceeded"] == launch["TtlAfterFailed"] == 1
        and launch["ResourceGroup"] == "a100-base"
        and launch["UserGroup"] == "reproduction"
        and stamp <= dt.datetime.fromisoformat(receipt["finish_utc"])
    ):
        raise ValueError("No confirmation of calibration release")
    log = read_json(folder / "overfit.json")
    pack = dict(
        decision="GO",
        scope=TRIAL,
        calibration_job=receipt["id"],
        tag=job,
        key=mark["key"],
        gpu=1,
        accelerator=cfg["accelerator"],
        cap=cfg["batch"]["atom_cap"],
        steps=cfg["total_steps"],
        signoff=sha(folder / "signoff.json"),
        architecture=STRUCTURE,
        dataset=PLAN,
        seconds_estimate=mark["estimate_seconds"],
        peak_gib=mark["peak_bytes"] / 2**30,
        smoke=[r["score"] for r in check_smoke(folder, cfg)],
        tiny=[log["trace"][k]["loss"] for k in (0, -1)],
        evidence={
            k: sha(prefix.with_suffix("." + k)) for k in ("yaml", "probe.json", "log", "job")
        },
    )
    review = folder / "review.json"
    if write:
        if review.exists():
            raise FileExistsError(review)
        save_json(pack, review)
    if pack != read_json(review):
        raise ValueError("No matching approval")
    return pack


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("job")
    p.add_argument("--sign", action="store_true")
    opts = p.parse_args()
    print(release(opts.root.resolve(), opts.job, opts.sign))
