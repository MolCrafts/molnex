"""Supervised graph-to-static-table calibration. A signed local preflight is required."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import batches, readout, statistics
from field_response.common import digest, read, require, save


@dataclass(frozen=True)
class Recipe:
    seed: int = 140
    width: int = 64
    batch: int = 64
    threads: int = 8
    iterations: int = 192
    peak: float = 0.0018
    decay: float = 0.0002
    clip: float = 8.0
    scale: float = 5.0
    energy: float = 1.55
    penalty: float = 0.04


def arguments(doc):
    p = argparse.ArgumentParser(description=doc)
    for key in ("root", "base", "run"):
        p.add_argument(key, type=Path)
    p.add_argument("--recipe", type=Path)
    return p


def settings(a):
    return Recipe(**read(a.recipe)) if a.recipe else Recipe()


def signature(root, cfg):
    require(
        cfg.width in (32, 64, 128)
        and cfg.batch in (32, 64, 128)
        and cfg.threads in (2, 4, 8, 16)
        and 1 <= cfg.iterations <= 512
        and 0 < cfg.peak < 0.01,
        "Invalid calibration",
    )
    design = {k: digest(root / "records" / (k + "-design.json")) for k in ("fit", "dev")}
    return dict(
        config=asdict(cfg),
        data=design,
        source=statistics.signature(),
        fingerprint={
            name: digest(Path(__file__).with_name(name))
            for name in ("readout.py", "batches.py", "reference.py", "preflight.py", "fit.py")
        },
        calibration=digest(root / "evidence/calibration.md"),
        cpu=platform.machine(),
        machine=next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "unknown",
        ),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device="cpu",
        dtype="float32",
    )


def setup(cfg):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    model = readout.Readout(cfg.width)
    loss = batches.Loss(model, cfg.energy, cfg.penalty, cfg.scale)
    optimizer = adam(cfg, model)
    return model, loss, optimizer


def adam(cfg, model):
    return torch.optim.AdamW(
        model.parameters(), lr=cfg.peak, weight_decay=cfg.decay, betas=(0.90, 0.97), eps=1e-7
    )


def step(cfg, loss, optimizer, batch, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    y, f, e, reg = loss(batch.inputs, *batch.stats)
    y.backward()
    norm = torch.nn.utils.clip_grad_norm_(loss.parameters(), cfg.clip, error_if_nonfinite=True)
    require(torch.isfinite(y) and f.min() > -1e-2 and e.min() >= 0, "Invalid objective")
    optimizer.step()
    return np.array(
        [
            float(y.detach()),
            float(norm),
            float(reg.detach()),
            float(f.detach().clamp_min(0).sqrt().mean()),
            float(e.detach().sqrt().mean()),
        ]
    )


@torch.inference_mode()
def validate(loss, data):
    loss.eval()
    rows = []
    for batch in data:
        _, f, e, _ = loss(batch.inputs, *batch.stats)
        rows.append(torch.stack((f, e), dim=1))
    result = torch.cat(rows)
    require(torch.isfinite(result).all() and float(result.min()) >= -0.001, "Invalid validation")
    y = result.clamp_min(0).sqrt().double().numpy()
    loss.train()
    return dict(
        mean=y.mean(0).tolist(),
        p95=np.quantile(y, 0.95, axis=0).tolist(),
        worst=y.max(0).tolist(),
        score=float(np.mean(y[:, 0] / 17 + y[:, 1] / 5.8) / 2),
    )


def atomic(path, obj):
    tmp = path.with_suffix(".pending")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return digest(path)


def checkpoint(path, model, optimizer, stamp, **state):
    return atomic(
        path,
        dict(
            network=model.state_dict(), optimizer=optimizer.state_dict(), stamp=stamp, state=state
        ),
    )


def restore(path, model, optimizer, stamp):
    resume = torch.load(path, map_location="cpu", weights_only=True)
    require(resume["stamp"] == stamp, "Wrong checkpoint")
    model.load_state_dict(resume["network"], strict=True)
    optimizer.load_state_dict(resume["optimizer"])
    return resume["state"]


def open_gate(a, cfg, signature_digest):
    gate = a.run / "verified.json"
    receipt = read(gate, signature_digest)
    require(
        receipt["setup"] == signature(a.root, cfg)
        and receipt["passed"] is True
        and all(
            k in receipt for k in ("parity", "symmetry", "overfit", "compile", "sizes", "resume")
        ),
        "Failed or stale preflight",
    )
    return signature_digest


def train(a):
    cfg = settings(a)
    stamp = open_gate(a, cfg, a.permit)
    require(not (a.run / "result.json").exists(), "Completed run")
    model, loss, optimizer = setup(cfg)
    dev = batches.prepare(statistics.Records(a.root, a.base, "dev"), cfg.batch)
    data = batches.prepare(statistics.Records(a.root, a.base, "fit"), cfg.batch)
    start = time.monotonic()
    latest = a.run / "restart.pt"
    target = a.run / "selected.pt"
    best = math.inf
    chosen = 0
    first = 1
    if a.resume:
        st = restore(latest, model, optimizer, stamp)
        first = st["iteration"] + 1
        best, chosen = st["best"], st["chosen"]
        require(digest(target) == st["selected_digest"], "Selected model changed")
    else:
        require(not latest.exists() and not target.exists(), "Existing run")
        print("initial", validate(loss, dev), flush=True)
    for epoch in range(first, cfg.iterations + 1):
        t0 = time.monotonic()
        stats = []
        order = np.random.default_rng(cfg.seed + epoch).permutation(len(data))
        for j, k in enumerate(order):
            position = epoch - 1 + (j + 1) / len(order)
            lr = (
                cfg.peak
                * min(1.0, 0.1 + 0.9 * position / 4)
                * (0.025 + 0.975 * (1 + math.cos(math.pi * position / cfg.iterations)) / 2)
            )
            stats.append(step(cfg, loss, optimizer, data[k], lr))
        mean = validate(loss, dev)
        if mean["score"] < best:
            best = mean["score"]
            chosen = epoch
            atomic(
                target,
                dict(stamp=stamp, config=asdict(cfg), iteration=epoch, network=model.state_dict()),
            )
        selected = digest(target)
        checkpoint(
            latest,
            model,
            optimizer,
            stamp,
            iteration=epoch,
            chosen=chosen,
            selected_digest=selected,
            best=best,
        )
        y = np.stack(stats)
        info = dict(
            iteration=epoch,
            learning_rate=lr,
            seconds=time.monotonic() - t0,
            loss=float(y[:, 0].mean()),
            train=y[:, 3:].mean(0).tolist(),
            dev=mean,
            max_norm=float(y[:, 1].max()),
            clipped=int((y[:, 1] > cfg.clip).sum()),
            regularizer=float(y[:, 2].mean()),
            selected=chosen,
        )
        with (a.run / "metrics.jsonl").open("a") as out:
            out.write(json.dumps(info, allow_nan=False, sort_keys=True) + "\n")
        print(
            epoch,
            round(info["loss"], 5),
            np.round(info["train"], 4),
            np.round(mean["mean"], 4),
            np.round(mean["p95"], 4),
            chosen,
            info["clipped"],
            round(info["seconds"], 2),
            flush=True,
        )
    best_state = torch.load(target, map_location="cpu", weights_only=True)
    require(best_state["stamp"] == stamp and best_state["iteration"] == chosen, "Model mismatch")
    model.load_state_dict(best_state["network"], strict=True)
    measured = validate(loss, dev)
    require(abs(measured["score"] - best) < 1e-6, "Unreproducible development score")
    print(
        save(
            a.run / "result.json",
            dict(
                preflight=stamp,
                elapsed=time.monotonic() - start,
                best=measured,
                selected=chosen,
                model=digest(target),
                parameters=sum(p.numel() for p in model.parameters()),
                metrics=digest(a.run / "metrics.jsonl"),
            ),
        )
    )
    latest.unlink()


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--permit", required=True)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
