"""Deterministic fitting and restart support, updating only the two message layers."""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from density_batches import epoch, plan
from packed import sha
from reference import VERSION
from routed.effective_loss import METRICS, WEIGHTS, objective
from routed.message import Effective
from train import SEED, atomic_save, load_weights, read_json_lines, save_json
from train_permanent import CAPACITY, CLIP, WARMUP
from verification import describe

LR = 0.0005
EPOCHS = 8
CHECKPOINT_EVERY = 1024


def fresh(d, arm, parent):
    torch.manual_seed(SEED)
    net = Effective.start(arm, parent, SEED).to(d.device)
    weights = torch.tensor(WEIGHTS, dtype=torch.float64, device=d.device)
    return net, weights


def learning_rate(step, total):
    if step < WARMUP:
        return 0.1 + 0.9 * step / WARMUP
    phase = math.pi * (step - WARMUP) / max(total - WARMUP, 1)
    return 0.01 + 0.99 * (0.5 + 0.5 * math.cos(phase))


def update(net, batch, weights, opt):
    opt.zero_grad(set_to_none=True)
    loss, metrics, _ = objective(net, batch, weights)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.layers.parameters(), CLIP, error_if_nonfinite=True)
    opt.step()
    return loss.detach(), metrics.detach(), norm


@torch.no_grad()
def evaluate(net, d, weights, ids):
    slots, lengths, _, cap = plan(d, ids, CAPACITY)
    loader = torch.as_tensor(slots, device=d.device)
    records, errors, peaks = [], [], []
    for batch, size in zip(loader, lengths, strict=True):
        b = d.batch(batch, cap)
        _, v, q = objective(net, b, weights)
        records.append(v[:size])
        totals = q.new_zeros(len(batch)).index_add(0, b["owner"], q * b["mask"])
        errors.append((totals - b["net"]).abs().max())
        peaks.append((q * b["mask"]).abs().max())
    values = torch.cat(records).cpu()
    drift, peak = float(torch.stack(errors).max()), float(torch.stack(peaks).max())
    if (
        values.shape != (len(ids), len(METRICS))
        or not torch.isfinite(values).all()
        or not drift < 1e-10
        or not math.isfinite(peak)
    ):
        raise ValueError(f"Invalid evaluation or charge drift {drift}")
    return values, drift, peak


def publish(log, history):
    tmp = log.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in history))
    os.replace(tmp, log)
    print("metrics", history[-1], flush=True)


def fit(d, parent, cfg, key, folder, *, smoke=False, resume=False):
    arm = cfg["arm"]
    net, w = fresh(d, arm, parent)
    params = net.layers.parameters()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    counts = np.cumsum([0] + cfg["steps_by_epoch"]).tolist()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: learning_rate(i, counts[-1]))
    stop = (320 if resume else 160) if smoke else counts[-1]
    last = folder / "last.pt"
    log = folder / "metrics.jsonl"
    folder.mkdir(parents=True, exist_ok=True)
    step = seen = 0
    elapsed = 0.0
    history = []
    partial = torch.zeros_like(w)
    grad = w.new_zeros(max(cfg["steps_by_epoch"]))
    ids = d.held[:512] if smoke else d.held
    probe = np.random.default_rng(SEED).permutation(d.train)[:2048]

    def measure():
        values, drift, maximum = evaluate(net, d, w, ids)
        stats = dict(
            val=values.mean(0).tolist(),
            val_p90=values.quantile(0.9, dim=0).tolist(),
            drift=drift,
            max_charge=maximum,
        )
        if smoke:
            stats["probe_loss"] = float(evaluate(net, d, w, probe)[0].mean(0) @ w.cpu())
        return stats

    def checkpoint():
        state = dict(
            key=key,
            counts=counts,
            smoke=smoke,
            step=step,
            seen=seen,
            partial=partial,
            gradients=grad,
            layers=net.layers.state_dict(),
            optimizer=opt.state_dict(),
            schedule=sched.state_dict(),
            history=history,
            elapsed=elapsed + time.perf_counter() - start,
        )
        atomic_save(state, last)

    if (folder / "complete.json").exists():
        raise FileExistsError(folder)
    if resume:
        ck = load_weights(last, "cpu")
        if ck["key"] != key or ck["counts"] != counts or ck["smoke"] != smoke:
            raise ValueError("Changed resume inputs")
        net.layers.load_state_dict(ck["layers"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["schedule"])
        step, seen = ck["step"], ck["seen"]
        elapsed, history = ck["elapsed"], ck["history"]
        partial, grad = ck["partial"].to(d.device), ck["gradients"].to(d.device)
        if (
            not 0 < step <= stop
            or step != sched.last_epoch
            or history[-1]["step"] > step
            or not math.isclose(
                opt.param_groups[0]["lr"], LR * learning_rate(step, counts[-1]), rel_tol=1e-12
            )
        ):
            raise ValueError("Resume index or scheduler mismatch")
        if smoke:
            if step != 160 or history != read_json_lines(log):
                raise ValueError("Wrong smoke state")
            stats = measure()
            expected = torch.tensor(
                history[-1]["val"] + [history[-1]["probe_loss"]], dtype=torch.float64
            )
            actual = torch.tensor(stats["val"] + [stats["probe_loss"]], dtype=torch.float64)
            torch.testing.assert_close(expected, actual, atol=1e-9, rtol=1e-9)
            save_json(
                dict(
                    step=step,
                    max_error=float((actual - expected).abs().max()),
                    lr=sched.get_last_lr()[0],
                ),
                folder / "restored.json",
            )
        else:
            publish(log, history)
    elif log.exists() or last.exists():
        raise FileExistsError(folder)
    else:
        history.append(dict(step=0, **measure()))
        publish(log, history)
    start = time.perf_counter()
    for ep in range(len(counts) - 1):
        if step >= counts[ep + 1] or step >= stop:
            continue
        slots, lengths, _, cap = epoch(d, ep, CAPACITY)
        begin = step - counts[ep]
        loader = torch.as_tensor(slots, device=d.device)
        if seen != int(lengths[:begin].sum()) or len(slots) != counts[ep + 1] - counts[ep]:
            raise ValueError("Epoch order changed")
        for j in range(begin, len(slots)):
            _, values, norm = update(net, d.batch(loader[j], cap), w, opt)
            sched.step()
            n = int(lengths[j])
            grad[j] = norm
            partial += values[:n].sum(0)
            seen += n
            step += 1
            if step == stop:
                break
            if step % CHECKPOINT_EVERY == 0 and step < counts[ep + 1]:
                print(arm, step, (partial / seen).tolist(), flush=True)
                checkpoint()
        stats = measure()
        net.assert_parent(parent)
        sample = grad[: step - counts[ep]]
        history.append(
            dict(
                step=step,
                epoch=ep + 1,
                train=(partial / seen).tolist(),
                seen=seen,
                grad_norm=describe(sample),
                clip_fraction=float((sample > CLIP).double().mean()),
                lr=sched.get_last_lr()[0],
                elapsed=elapsed + time.perf_counter() - start,
                **stats,
            )
        )
        if step == counts[ep + 1]:
            if seen != len(d.train):
                raise ValueError("Samples missed or repeated")
            partial.zero_()
            grad.zero_()
            seen = 0
        checkpoint()
        publish(log, history)
    if step != stop:
        raise ValueError("Missing updates")
    if smoke:
        return
    if (
        seen
        or len(history) != len(counts)
        or any(
            h["step"] != counts[i] or h["seen"] != len(d.train)
            for i, h in enumerate(history[1:], 1)
        )
    ):
        raise ValueError("Incomplete training history")
    values, drift, peak = evaluate(net, d, w, d.held)
    torch.testing.assert_close(
        values.mean(0), torch.tensor(history[-1]["val"], dtype=values.dtype), atol=1e-9, rtol=1e-9
    )
    print("evaluating training data", flush=True)
    seen_values, train_drift, train_peak = evaluate(net, d, w, d.train)
    net.assert_parent(parent)
    header = dict(
        key=key, step=step, arm=arm, labels=VERSION, parent=cfg["parent"], target="effective"
    )
    atomic_save(
        dict(**header, weights=net.cpu().state_dict(), elements=net.elements), folder / "model.pt"
    )
    atomic_save(dict(scores=values, indices=torch.as_tensor(d.held)), folder / "predictions.pt")
    result = dict(
        **header,
        metrics=values.mean(0).tolist(),
        metric_names=METRICS,
        drift=drift,
        train_drift=train_drift,
        max_charge=peak,
        train_max_charge=train_peak,
        train_metrics=seen_values.mean(0).tolist(),
        weights_sha256=sha(folder / "model.pt"),
        scores_sha256=sha(folder / "predictions.pt"),
    )
    save_json(result, folder / "complete.json")
    print("completed", result, flush=True)
