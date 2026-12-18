"""Permanent model training with independent calibration and a deterministic resume point."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from density_batches import benchmark, epoch, plan
from packed import sha
from permanent import METRICS, NATIVE_DENSITY, WEIGHTS, DensityDataset, Permanent, objective
from tiny_density import overfit
from train import (
    SEED,
    atomic_save,
    audit_dataset,
    configuration,
    fingerprint,
    load_weights,
    read_json,
    read_json_lines,
    record,
    require_go,
    save_json,
)
from verification import describe, sync
from verify_permanent import parity

CAPACITY = 4096
EPOCHS = 32
WARMUP = 256
CLIP = 50.0
LR = 0.001
FILES = (
    "permanent.py",
    "axes.py",
    "density_cache.py",
    "verify_permanent.py",
    "tiny_density.py",
    "density_batches.py",
    "train_permanent.py",
)


def spec(root, device):
    config = configuration(root, device, "b5")
    if sha(root / "density/manifest.json") != NATIVE_DENSITY:
        raise ValueError("Unregistered MolPy geometry")
    config["code"].update({name: sha(Path(__file__).with_name(name)) for name in FILES})
    config.update(
        epochs=EPOCHS,
        layers=4,
        width=256,
        lr=LR,
        clip=CLIP,
        density=NATIVE_DENSITY,
        schedule="linear warmup then cosine to 1 percent",
        warmup=WARMUP,
        batch={
            "atom_cap": CAPACITY,
            "bond_cap": CAPACITY * 9 // 8,
            "molecule_cap": CAPACITY // 16,
        },
        weights=dict(zip(METRICS, WEIGHTS, strict=True)),
    )
    return config


def fresh(d):
    torch.manual_seed(SEED)
    model = Permanent(d.prior).double().to(d.device)
    w = torch.tensor(WEIGHTS, dtype=torch.float64, device=d.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sizes = [len(epoch(d, i, CAPACITY)[0]) for i in range(EPOCHS)]
    counts = np.cumsum([0] + sizes).tolist()

    def scale(i):
        if i < WARMUP:
            return 0.1 + 0.9 * i / WARMUP
        return 0.01 + 0.99 * (
            0.5 + 0.5 * math.cos(math.pi * (i - WARMUP) / (counts[-1] - WARMUP))
        )

    return model, w, opt, torch.optim.lr_scheduler.LambdaLR(opt, scale), counts


@torch.no_grad()
def evaluate(model, d, w, ids, *, save_tables=False):
    model.eval()
    slots, counts, used, cap = plan(d, ids, CAPACITY)
    loader = torch.as_tensor(slots, device=d.device)
    collected = []
    tables = {}
    drifts = []
    populations = []
    for batch, n, (atoms, _) in zip(loader, counts, used, strict=True):
        b = d.batch(batch, cap)
        _, values, pred = objective(model, b, w)
        collected.append(values[:n])
        q = pred["charge"]
        total = q.new_zeros(len(batch)).index_add(0, b["owner"], q * b["mask"])
        drifts.append((total - b["net"]).abs().max())
        populations.append(pred["valence"][:atoms].min())
        if save_tables:
            for k, v in pred.items():
                tables.setdefault(k, []).append(v[:atoms].clone())
    model.train()
    metrics = torch.cat(collected).cpu()
    drift = torch.stack(drifts).max().item()
    valence = torch.stack(populations).min().item()
    if (
        not torch.isfinite(metrics).all()
        or not drift < 1e-10
        or not np.isfinite(valence)
        or len(metrics) != len(ids)
    ):
        raise ValueError("Invalid permanent predictions")
    return metrics, drift, valence, {k: torch.cat(v).cpu() for k, v in tables.items()}


def fit(d, key, folder, *, until=None, resume=False):
    folder.mkdir(parents=True, exist_ok=True)
    model, w, opt, schedule, counts = fresh(d)
    smoke = until is not None
    end = until if smoke else counts[-1]
    checkpoint = folder / "last.pt"
    held = d.held[:512] if smoke else d.held
    step = seen = 0
    partial = torch.zeros_like(w)
    if resume:
        state = load_weights(checkpoint, "cpu")
        if state["key"] != key or state["smoke"] != smoke or state["counts"] != counts:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        step = state["step"]
        if not 0 < step <= end or step != schedule.last_epoch:
            raise ValueError("Wrong checkpoint step")
        partial = state["partial"].to(d.device)
        seen = state["seen"]
        print("resume", step, seen, flush=True)
        if smoke:
            before = read_json_lines(folder / "metrics.jsonl")[-1]
            initial = torch.tensor(before["val"], dtype=torch.float64)
            actual = evaluate(model, d, w, held)[0].mean(0)
            torch.testing.assert_close(actual, initial, atol=1e-9, rtol=1e-9)
            save_json(
                dict(step=step, diff=float((actual - initial).abs().max())),
                folder / "restored.json",
            )
    elif checkpoint.exists() or (folder / "metrics.jsonl").exists():
        raise FileExistsError(folder)
    else:
        val, drift, pop, _ = evaluate(model, d, w, held)
        record(folder, step=0, val=val.mean(0).tolist(), drift=drift, valence_min=pop)

    def save():
        atomic_save(
            dict(
                key=key,
                step=step,
                smoke=smoke,
                counts=counts,
                seen=seen,
                partial=partial,
                weights=model.state_dict(),
                optimizer=opt.state_dict(),
                schedule=schedule.state_dict(),
            ),
            checkpoint,
        )

    sync(d.device)
    t = time.perf_counter()
    for ep in range(EPOCHS):
        if step >= counts[ep + 1] or step >= end:
            continue
        slots, lengths, _, cap = epoch(d, ep, CAPACITY)
        loader = torch.as_tensor(slots, device=d.device)
        start = step - counts[ep]
        if seen != int(lengths[:start].sum()) or len(loader) != counts[ep + 1] - counts[ep]:
            raise ValueError("Wrong sample order")
        norms = []
        for i in range(start, len(loader)):
            b = d.batch(loader[i], cap)
            opt.zero_grad(set_to_none=True)
            loss, v, _ = objective(model, b, w)
            loss.backward()
            norms.append(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), CLIP, error_if_nonfinite=True
                )
            )
            opt.step()
            schedule.step()
            n = int(lengths[i])
            partial += v.detach()[:n].sum(0)
            seen += n
            step += 1
            if step == end:
                break
            if not smoke and step % 200 == 0 and step < counts[ep + 1]:
                save()
                print("step", step, (partial / seen).tolist(), flush=True)
        val, drift, pop, _ = evaluate(model, d, w, held)
        grad = torch.stack(norms)
        record(
            folder,
            step=step,
            epoch=ep + 1,
            train=(partial / seen).tolist(),
            seen=seen,
            val=val.mean(0).tolist(),
            val_p90=val.quantile(0.9, dim=0).tolist(),
            drift=drift,
            valence_min=pop,
            grad_norm=describe(grad),
            clip_fraction=float((grad > CLIP).double().mean()),
            lr=schedule.get_last_lr()[0],
            elapsed=time.perf_counter() - t,
        )
        if step == counts[ep + 1]:
            if seen != len(d.train):
                raise ValueError("Missing molecule")
            seen = 0
            partial.zero_()
        save()
    if step != end:
        raise ValueError("Truncated training")
    if smoke:
        return
    val, drift, pop, tables = evaluate(model, d, w, d.held, save_tables=True)
    final, train_drift, train_pop, _ = evaluate(model, d, w, d.train)
    atomic_save(
        dict(
            weights=model.state_dict(),
            prior=d.prior,
            key=key,
            step=step,
            arm="b5",
            labels=d.book["version"],
        ),
        folder / "model.pt",
    )
    atomic_save(
        dict(scores=val, indices=torch.as_tensor(d.held), drift=drift, tables=tables),
        folder / "predictions.pt",
    )
    save_json(
        dict(
            key=key,
            step=step,
            metrics=val.mean(0).tolist(),
            drift=drift,
            metric_names=METRICS,
            valence_min=pop,
            train_metrics=final.mean(0).tolist(),
            train_drift=train_drift,
            train_valence_min=train_pop,
            weights_sha256=sha(folder / "model.pt"),
            scores_sha256=sha(folder / "predictions.pt"),
        ),
        folder / "complete.json",
    )
    if min(train_pop, pop) <= 0:
        raise ValueError("Non-positive population, model invalid for export")


def calibrate(d, config, folder):
    folder.mkdir(parents=True, exist_ok=True)
    save_json(config, folder / "config.json")
    model, w, *_ = fresh(d)
    check = parity(model, d, w, CLIP)
    save_json(check, folder / "parity.json")
    print("parity passed", flush=True)
    trace = overfit(d, folder, steps=2048, lr=LR, clip=CLIP)["trace"]
    start, end = trace[0], trace[-1]
    if (
        end["loss"] > 0.25 * start["loss"]
        or end["scores"][0] > 1.0
        or end["scores"][1] > 0.25
        or end["valence_min"] <= 0
        or not all(x > y for x, y in zip(start["scores"], end["scores"], strict=True))
    ):
        raise ValueError("Did not learn all permanent outputs")
    save_json(benchmark(model, d, w, CLIP), folder / "performance.json")
    key = fingerprint(config)
    fit(d, key, folder / "smoke", until=160)
    save_json(dict(pid=os.getpid(), key=key), folder / "resume_point.json")


def recover(root, d, config, folder):
    key = fingerprint(config)
    point = read_json(folder / "resume_point.json")
    if (
        point["key"] != key
        or point["pid"] == os.getpid()
        or fingerprint(read_json(folder / "config.json")) != key
    ):
        raise ValueError("Use a new process with the same configuration")
    path = folder / "smoke"
    fit(d, key, path, until=320, resume=True)
    rows = read_json_lines(path / "metrics.jsonl")
    if (
        [r["step"] for r in rows] != [0, 160, 320]
        or rows[-1]["valence_min"] <= 0
        or not all(a > b for a, b in zip(rows[0]["val"][:5], rows[-1]["val"][:5], strict=True))
    ):
        raise ValueError("Failed validation at recovery")
    (path / "last.tmp").write_bytes(b"incomplete")
    if load_weights(path / "last.pt", "cpu")["step"] != 320:
        raise ValueError("Lost checkpoint")
    (path / "last.tmp").unlink()
    files = [
        "config.json",
        "parity.json",
        "overfit.json",
        "performance.json",
        "smoke/metrics.jsonl",
        "smoke/restored.json",
        "resume_point.json",
    ]
    save_json(
        dict(
            decision="GO",
            scope="B5 permanent electrostatics only",
            key=key,
            physical_check=audit_dataset(root),
            evidence={k: sha(folder / k) for k in files},
        ),
        folder / "signoff.json",
    )
    print("verified b5", key, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("calibrate", "recover", "train", "resume"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--stage", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    root = args.root.resolve()
    config = spec(root, torch.device(args.device))
    folder = root / "calibration/b5"
    if args.action in ("train", "resume"):
        require_go(config, folder)
        for arm in ("e1", "e2"):
            out = root / "runs" / arm
            info = read_json(out / "complete.json")
            if info["weights_sha256"] != sha(out / "model.pt") or info["scores_sha256"] != sha(
                out / "predictions.pt"
            ):
                raise ValueError("Unverified control")
    t = time.perf_counter()
    d = DensityDataset(args.stage or root, args.device)
    print("load", time.perf_counter() - t, config["accelerator"], flush=True)
    if args.action == "calibrate":
        calibrate(d, config, folder)
    elif args.action == "recover":
        recover(root, d, config, folder)
    else:
        fit(d, fingerprint(config), root / "runs/b5", resume=args.action == "resume")


if __name__ == "__main__":
    main()
