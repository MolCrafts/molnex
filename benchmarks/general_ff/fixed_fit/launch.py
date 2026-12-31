"""Execute a staged readout task. No path from a preflight to production without approval."""

from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path

import numpy as np

from fixed_fit.contract import (
    BENCHMARK_STEPS,
    BUCKETS,
    RESUME,
    SMOKE,
    digest,
    manifest,
    read,
    require,
    save,
    setup,
    signature,
    tiny_steps,
)
from fixed_fit.parity import CHECKS, explain, parity
from fixed_fit.preflight import calibrate, choose, recover, tiny
from fixed_fit.solver import compiled
from fixed_fit.trainer import fit


def verify_tiny(items, model):
    require(set(items) == set(model.LIMITS), "Missing tiny-set test")
    for name, spec in model.LIMITS.items():
        cell = items[name]
        initial = np.array(cell["initial"])
        tail = np.array(cell["last16"])
        limit = np.asarray(spec)
        mask = limit > 0
        require(
            cell["updates"] == tiny_steps(model)
            and len(cell["ids"]) > 0
            and initial.shape == tail.shape == limit.shape
            and (initial[mask] > 0).all()
            and (tail >= 0).all()
            and (tail[mask] < initial[mask] * limit[mask]).all()
            and (initial[~mask] == 0).all()
            and (tail[~mask] == 0).all()
            and np.isfinite(initial).all()
            and np.isfinite(tail).all(),
            "Tiny overfit",
        )


def verify_cells(model, cells, cfg):
    require(
        [v["cap"] for v in cells] == list(model.CAPS) and cfg["capacity"] == choose(model, cells),
        "Missing calibration",
    )
    for cell in cells:
        parity_row = cell["parity"]
        require(
            all(0 <= parity_row[k] < model.TOL for k in (*CHECKS, "whole"))
            and len(parity_row["per_head"]) == model.HEADS
            and min(parity_row["per_head"]) > 0,
            "Inactive head or parity",
        )
        for bucket in BUCKETS:
            b = cell["buckets"][bucket]
            require(
                0 < b["units_s"] < math.inf
                and 0 < b["step_ms"] < math.inf
                and b["training"]["updates"] == BENCHMARK_STEPS
                and 0 < cell["layout"][bucket]["fill"] <= 1,
                "Missing or invalid benchmark",
            )
        if cfg["capacity"] == cell["cap"]:
            require(cfg["layout"] == cell["layout"], "Layout or order changed")


def review(root, model):
    ev = root / "evidence"
    trial = read(ev / "calibration.json")
    restart = read(ev / "recovery.json")
    host = read(ev / "cpu-fit.json")
    cfg = trial["config"]
    key = signature(cfg)
    require(
        key == trial["key"] == restart["key"]
        and cfg["task"] == manifest(root, model) == host["task"],
        "Missing exact preflight",
    )
    require(
        cfg["environment"]["device"] == "cuda"
        and "A100" in cfg["environment"]["name"]
        and host["environment"]["device"] == "cpu",
        "Wrong execution device",
    )
    for record in (host, trial):
        require(
            set(record["explain"]) == {"step", "predict"}
            and all(
                item["graphs"] == 1 and item["breaks"] == 0 for item in record["explain"].values()
            ),
            "Graph breaks",
        )
        verify_tiny(record["tiny"], model)
    require(
        all(0 <= host["parity"][k] < model.TOL for k in CHECKS)
        and [v["caps"][0] for v in host["plans"]] == list(model.CAPS),
        "Host parity",
    )
    cells = trial["trials"]
    verify_cells(model, cells, cfg)
    for i, c in enumerate(cells):
        require(
            host["plans"][i] == c["layout"] and read(ev / f"trial-{c['cap']}.json") == c,
            "Changed cell",
        )
    for c in (*cells, trial):
        require(
            c["free"] > 0.20 * c["total"] and 0 < c["reserved"] < 0.80 * c["total"], "Unsafe HBM"
        )
    require(
        trial["rejected_partial"] and restart["calibration"] == digest(ev / "calibration.json"),
        "Unverified restart",
    )
    require(
        restart["start"] == RESUME
        and restart["stop"] == SMOKE
        and 0 <= restart["optimizer_state_error"] < model.TOL
        and 0 <= restart["score_error"] < model.TOL,
        "Unstable restart",
    )
    require(
        [r["step"] for r in trial["smoke"]] == [RESUME, SMOKE]
        and all(0 < min(r["mean_grad"]) and max(r["max_grad"]) < math.inf for r in trial["smoke"]),
        "Smoke",
    )
    model.check_smoke(trial)
    paths = [
        "task.json",
        "calibration.json",
        "recovery.json",
        "smoke.pt",
        "expected.pt",
        "training.md",
        "cpu-fit.json",
        *[f"trial-{c}.json" for c in model.CAPS],
    ]
    evidence = {k: digest(ev / k) for k in paths}
    require(
        evidence["smoke.pt"] == trial["saved"] and evidence["expected.pt"] == trial["expected"],
        "Snapshot error",
    )
    return dict(decision="GO", config=cfg, key=key, evidence=evidence)


def cpu(root, env, data):
    model = data.model
    ev = root / "evidence"
    ops = compiled(model, "eager")
    rows = []
    for cap in model.CAPS:
        plans, c = data.plan(cap)
        for name in ("fit", "dev"):
            packed = data.batchset(plans, c, name)
            require(
                sum(int(data.live(b).sum()) for b in packed) == len(data.routes[name]),
                "Missing rows",
            )
            del packed
        rows.append(data.layout(plans, c))
        print("CPU", c, rows[-1]["fit"], flush=True)
    plans, c = data.plan(model.CAPS[0])
    graph = explain(data, data.pack(plans["fit"][0], c, steps=len(plans["fit"])))
    print(graph, flush=True)
    p = parity(data, c, ops)
    print(p, flush=True)
    tests = {k: tiny(data, c, ops[0], k) for k in model.LIMITS}
    print(
        "verified",
        save(
            ev / "cpu-fit.json",
            dict(
                task=manifest(root, model),
                environment=env,
                plans=rows,
                explain=graph,
                parity=p,
                tiny=tests,
            ),
        ),
        flush=True,
    )


def run(root, mode):
    root = root.resolve()
    module = read(root / "evidence/task.json")["module"]
    require(
        module
        in (
            "cloud_fit",
            "rigid_force",
            "multiframe",
            "directional_fit",
            "medium_fit",
            "rank_coulomb",
            "coupled_fit",
        ),
        "Unknown task",
    )
    model = importlib.import_module(module + ".kernel")
    samples = importlib.import_module(module + ".training").Samples
    task = manifest(root, model)
    print("protocol", signature(task), flush=True)
    if mode == "approve":
        print(save(root / "evidence/approval.json", review(root, model)), flush=True)
        return
    if mode == "fit":
        signed = read(root / "evidence/approval.json")
        require(signed == review(root, model), "Invalid signoff")
    device = "cpu" if mode == "cpu" else "cuda"
    env = setup(device)
    data = samples(root, device)
    require(data.model is model, "Mixed kernels")
    print(mode, env, flush=True)
    if mode == "fit":
        require(signed["config"]["environment"] == env, "Uncalibrated hardware")
        fit(root, env, signed, data)
    else:
        {"cpu": cpu, "calibrate": calibrate, "recover": recover}[mode](root, env, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("cpu", "calibrate", "recover", "approve", "fit"))
    a = p.parse_args()
    run(a.root, a.mode)
