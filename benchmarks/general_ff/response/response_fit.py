"""Deterministic plans, resumable updates, and validation on held-out molecules."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from response_core import (
    CAP,
    CLIP,
    EPOCHS,
    SEED,
    compute,
    initialize,
    optimizer_for,
    plan,
    step,
    system,
)
from tensor_source import digest

PER_EPOCH = 44
STEPS = EPOCHS * PER_EPOCH
PROBE_EPOCHS = 2


def write(data, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def key(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()


def vector(net):
    return torch.cat([param.detach().flatten().cpu() for param in net.parameters()])


def record_plan(d, epoch):
    raw = plan(d.sizes, d.ids("train"), CAP, SEED + epoch)
    if len(raw) != PER_EPOCH:
        raise ValueError("Unregistered number of updates")
    seen = np.concatenate([indices[:k] for n, indices, k in raw])
    if not np.array_equal(np.sort(seen), d.ids("train")):
        raise ValueError("Lost or repeated training molecules")
    for n, indices, k in raw:
        if (
            len(indices) != CAP // n
            or np.any(indices[k:] != -1)
            or np.any(d.sizes[indices[:k]] != n)
        ):
            raise ValueError("Incorrect matrix or atom budget")
    return raw, key([d.uid[i] for i in seen])


@torch.no_grad()
def validate(net, d):
    ids = d.ids("validation")
    T = []
    for block in d.to_device(plan(d.sizes, ids, CAP)):
        b = d.batch(block, net.arm)
        _, terms, alpha, p, info = compute(net, b)
        h, _ = system(b["xyz"], alpha)
        _, fail = torch.linalg.cholesky_ex(h)
        err = p - b["target"]
        n, _, k = block
        per_atom = torch.linalg.matrix_norm(err) / n
        iso = err.diagonal(dim1=-2, dim2=-1).mean(-1).abs()
        T.append(
            torch.stack(
                (
                    terms[:, 0],
                    terms[:, 1],
                    per_atom,
                    iso,
                    alpha.min(1).values,
                    alpha.max(1).values,
                    info.abs().double(),
                    fail.abs().double(),
                ),
                1,
            )[:k]
        )
    a = torch.cat(T, 0).cpu().numpy()
    if len(a) != len(ids) or not np.isfinite(a).all() or a[:, -2:].max():
        raise ValueError("Nonfinite, failed solve or unstable response")
    return dict(
        count=len(a),
        loss=float(50 * a[:, :2].sum(1).mean()),
        terms=a[:, :2].mean(0).tolist(),
        fro_per_atom=float(a[:, 2].mean()),
        iso_mae=float(a[:, 3].mean()),
        p95=np.quantile(a[:, 2:4], 0.95, axis=0).tolist(),
        worst=a[:, 2:4].max(0).tolist(),
        alpha=[float(a[:, 4].min()), float(a[:, 5].max())],
    )


def update_epoch(net, opt, sched, d, ep):
    start = time.perf_counter()
    raw, order = record_plan(d, ep)
    blocks = d.to_device(raw)
    profile = (
        torch.stack([step(net, d.batch(b, net.arm), opt, sched) for b in blocks]).cpu().numpy()
    )
    elapsed = time.perf_counter() - start
    count = sum(b[2] for b in blocks)
    weight = profile[:, 1:3].sum(0) / count
    if not np.isfinite(profile).all() or profile[:, 6].max() or profile[:, 3].max() <= 0:
        raise ValueError("Invalid response solve or gradient")
    return dict(
        epoch=ep + 1,
        step=(ep + 1) * len(raw),
        molecules=count,
        order=order,
        train=weight.tolist(),
        train_loss=float(weight.sum() * 50),
        grad_quantiles=np.quantile(profile[:, 3], [0, 0.5, 0.95, 1.0]).tolist(),
        clip_fraction=float((profile[:, 3] > CLIP).mean()),
        alpha=[float(profile[:, 4].min()), float(profile[:, 5].max())],
        seconds=elapsed,
        throughput=count / elapsed,
        lr=sched.get_last_lr(),
        val=validate(net, d),
    )


def fit(d, cfg, folder, *, resume=False, smoke=True):
    """Smoke runs and the gated full fit share optimizer, validation and I/O paths."""
    arm = cfg["arm"]
    if not smoke:
        from response_gate import require_go

        if d.device.type != "cuda" or folder.parent.name != "runs" or folder.name != arm:
            raise ValueError("Expected signed experiment directory and CUDA")
        require_go(cfg, folder.parents[1] / "calibration" / arm)
    net = initialize(arm, d.device)
    original = vector(net)
    opt, sched = optimizer_for(net, STEPS)
    end = PROBE_EPOCHS * (2 if resume else 1) if smoke else EPOCHS
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / "last.pt"
    ckpt = key(cfg)
    if resume:
        state = torch.load(last, weights_only=True, map_location="cpu")
        if state["key"] != ckpt or state["arm"] != arm or state["smoke"] != smoke:
            raise ValueError("Incompatible checkpoint")
        net.load_state_dict(state["weights"], strict=True)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start = state["epoch"]
        hist = state["history"]
        if (
            not 0 < start <= end
            or len(hist) != start + 1
            or state["step"] != start * PER_EPOCH
            or any(int(t["step"]) != state["step"] for t in opt.state.values())
            or sched.last_epoch != state["step"]
            or (smoke and start != PROBE_EPOCHS)
            or hist[-1]["order"] != record_plan(d, start - 1)[1]
        ):
            raise ValueError("Resume position mismatch")
        now = validate(net, d)
        if not math.isclose(now["loss"], hist[-1]["val"]["loss"], rel_tol=1e-11, abs_tol=1e-12):
            raise ValueError("Restored validation differs")
        if smoke:
            if last.with_suffix(".tmp").read_bytes() != b"interrupted":
                raise ValueError("Missing interrupted-save probe")
            restored = dict(
                from_epoch=start,
                from_step=state["step"],
                validation=now,
                lr=sched.get_last_lr(),
                checkpoint=digest(last),
            )
    else:
        if last.exists() or (folder / "complete.json").exists():
            raise FileExistsError("Explicit resume or a new output directory required")
        start = 0
        hist = [dict(epoch=0, step=0, val=validate(net, d))]
    for ep in range(start, end):
        item = update_epoch(net, opt, sched, d, ep)
        hist.append(item)
        if item["step"] != sched.last_epoch:
            raise ValueError("Unexpected step")
        atomic(
            dict(
                weights=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                arm=arm,
                epoch=ep + 1,
                step=item["step"],
                history=hist,
                key=ckpt,
                smoke=smoke,
            ),
            last,
        )
        write(hist, folder / "metrics.json")
        print(
            arm,
            "epoch",
            ep + 1,
            "training",
            item["train_loss"],
            "validation",
            item["val"]["loss"],
            item["val"]["fro_per_atom"],
            item["val"]["iso_mae"],
            "step/s",
            PER_EPOCH / item["seconds"],
            flush=True,
        )
    if smoke and not resume:
        last.with_suffix(".tmp").write_bytes(b"interrupted")
        return
    final = vector(net)
    report = dict(
        key=ckpt,
        arm=arm,
        epoch=end,
        step=end * PER_EPOCH,
        train_exposures=sum(v["molecules"] for v in hist[1:]),
        initial=hist[0]["val"],
        final=hist[-1]["val"],
        first_train=hist[1]["train_loss"],
        last_train=hist[-1]["train_loss"],
        movement=float((final - original).abs().max()),
        train_seconds=sum(v["seconds"] for v in hist[1:]),
        metrics=digest(folder / "metrics.json"),
    )
    if (
        not torch.isfinite(final).all()
        or report["movement"] <= 0
        or report["train_exposures"] != 4235 * end
        or report["final"]["loss"] >= report["initial"]["loss"]
        or report["last_train"] >= report["first_train"]
    ):
        raise ValueError(f"Fit did not pass {report}")
    if smoke:
        report.update(recovered=restored)
    else:
        model = folder / "model.pt"
        atomic(
            dict(key=ckpt, arm=arm, epoch=end, parent=cfg["parent"], weights=net.state_dict()),
            model,
        )
        report.update(model=digest(model))
    write(report, folder / "complete.json")
