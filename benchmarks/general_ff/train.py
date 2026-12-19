"""Bounded calibration, independent recovery and signed E1/E2 training on one device."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from network import ChargeReadout, objective
from packed import NATIVE_CACHE, ORIGINAL_CACHE, Dataset, caps, sha
from verification import benchmark, describe, flat, reference_checks, run_overfit, sync

SEED = 137
BATCH = 64
EPOCHS = 16
CACHE = ORIGINAL_CACHE
NATIVE_SPLIT = "2c97b9e65ded78cce7d2c831ef351bfabe951a810eaf08e62af9fafcee635b6e"
NATIVE_CHECK = "7d4fcad37a116bddcf673fcc5678e9cc3846fce53a902b744dbb03673e092bdd"
PANEL = "c858f263cf59cc8b94cc715b83689d5868a4c2b6cc863ba415fc0a9c69722767"
SPLIT = "50937898212acfb1b694a18971e0524b1acf422ce67d1a69599a1568a6507683"
CODE = ("network.py", "packed.py", "train.py", "verification.py", "reference.py")


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def save_json(data, path):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text())


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def training_inputs(root):
    """Only the independently checked native split is eligible for a fresh fit."""
    if sha(root / "cache/manifest.json") != NATIVE_CACHE or sha(root / "qm/panel.json") != PANEL:
        raise ValueError("Unregistered inputs or historical replay")
    if (
        sha(root / "split-check-molpy.json") != NATIVE_CHECK
        or sha(root / "split-molpy.tsv") != NATIVE_SPLIT
        or sha(root / "split.tsv") != SPLIT
    ):
        raise ValueError("Unregistered split")
    split = read_json(root / "split-check-molpy.json")
    if (
        not split["training_eligible"]
        or split["split"] != NATIVE_SPLIT
        or split["original"] != SPLIT
        or split["overlap"]
        or split["native_overlap"]
        or split["native_panel_overlap"] != [0, 0]
        or split["molecules"] != 62170
        or split["panel"] != PANEL
        or split["cache"] != NATIVE_CACHE
        or split["extra_scaffolds"] != 54
    ):
        raise ValueError("Invalid topology or scaffold split")


def configuration(root, device, arm):
    training_inputs(root)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        accelerator = torch.cuda.get_device_name()
    else:
        accelerator = platform.processor() or platform.machine()
    return dict(
        arm=arm,
        seed=SEED,
        epochs=EPOCHS,
        batch=BATCH,
        layers=5,
        width=192,
        dtype="float64",
        optimizer="AdamW",
        lr=0.001,
        weight_decay=0.01,
        clip=5,
        schedule="cosine",
        device=str(device),
        accelerator=accelerator,
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        data=NATIVE_CACHE,
        panel=PANEL,
        split=NATIVE_SPLIT,
        split_check=NATIVE_CHECK,
        code={k: sha(Path(__file__).with_name(k)) for k in CODE},
    )


def fresh(d, arm):
    torch.manual_seed(SEED)
    net = ChargeReadout().double().to(d.device)
    weights = torch.tensor([1.0, 0.0], device=d.device, dtype=torch.float64)
    if arm == "e2":
        weights = 1 / d.baseline[d.train].mean(0).to(d.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    total = EPOCHS * ((len(d.train) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    return net, weights, opt, sched


def load_weights(path, device):
    return torch.load(path, map_location=device, weights_only=True)


@torch.no_grad()
def evaluate(net, d, weights, ids, include_q=False):
    net.eval()
    loader, sizes = d.plan(ids, BATCH)
    results = []
    output = []
    leak = []
    for batch, extent in zip(loader, sizes, strict=True):
        b = d.batch(batch, caps(extent))
        _, v, q = objective(net, b, weights)
        results.append(v)
        charges = b["net"].new_zeros(BATCH, dtype=q.dtype).index_add(0, b["owner"], q * b["mask"])
        leak.append((charges - b["net"]).abs().max())
        if include_q:
            output.append(q[: int(extent[0])])
    metrics = torch.cat(results)[: len(ids)].cpu()
    net.train()
    worst = float(torch.stack(leak).max())
    if not torch.isfinite(metrics).all() or not worst < 1e-10:
        raise ValueError(f"Invalid evaluation. Charge drift {worst}")
    return metrics, worst, (torch.cat(output).cpu() if include_q else None)


def read_json_lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def record(out, **item):
    with (out / "metrics.jsonl").open("a") as f:
        print(json.dumps(item, allow_nan=False), file=f)
    print(item, flush=True)


def fit(d, arm, key, out, end, *, resume=False, smoke=False):
    """Resume the same permutation, scheduler and optimizer in a fresh process."""
    out.mkdir(exist_ok=True, parents=True)
    path = out / "last.pt"
    model, w, opt, schedule = fresh(d, arm)
    steps = (len(d.train) + BATCH - 1) // BATCH
    global_step = 0
    partial = torch.zeros(3, device=d.device, dtype=torch.float64)
    seen = 0
    if resume:
        state = load_weights(path, "cpu")
        if state["key"] != key or state["smoke"] != smoke:
            raise ValueError("Incompatible restart")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        global_step = state["step"]
        if global_step != schedule.last_epoch or not 0 < global_step <= end:
            raise ValueError("Invalid resume step")
        partial = state["partial"].to(d.device)
        seen = state["seen"]
        if seen != (global_step % steps) * BATCH:
            raise ValueError("Checkpoint sample count")
        print("resume", global_step, seen, flush=True)
    elif path.exists() or (out / "metrics.jsonl").exists():
        raise FileExistsError(out)
    held = d.held[:512] if smoke else d.held
    if global_step == 0:
        baseline, drift, _ = evaluate(model, d, w, held)
        record(out, step=0, val=baseline.mean(0).tolist(), max_charge_error=drift)
    sync(d.device)
    start = time.perf_counter()

    def checkpoint():
        atomic_save(
            dict(
                weights=model.state_dict(),
                optimizer=opt.state_dict(),
                schedule=schedule.state_dict(),
                step=global_step,
                partial=partial,
                seen=seen,
                key=key,
                smoke=smoke,
            ),
            path,
        )

    for ep in range(global_step // steps, EPOCHS):
        if global_step >= end:
            break
        order = d.train[np.random.default_rng(SEED + ep).permutation(len(d.train))]
        loader, sizes = d.plan(order, BATCH)
        norms = []
        for i in range(global_step % steps, len(loader)):
            b = d.batch(loader[i], caps(sizes[i]))
            opt.zero_grad(set_to_none=True)
            loss, v, _ = objective(model, b, w)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            norms.append(norm)
            opt.step()
            schedule.step()
            count = min(BATCH, len(order) - i * BATCH)
            partial += v.detach()[:count].sum(0)
            seen += count
            global_step += 1
            if i + 1 == steps or global_step == end:
                break
            if not smoke and global_step % 400 == 0:
                checkpoint()
                print("step", global_step, "train", (partial / seen).tolist(), flush=True)
        val, drift, _ = evaluate(model, d, w, held)
        stacked = torch.stack(norms)
        record(
            out,
            step=global_step,
            epoch=ep + 1,
            seen=seen,
            train=(partial / seen).tolist(),
            val=val.mean(0).tolist(),
            val_p90=val.quantile(0.9, dim=0).tolist(),
            lr=schedule.get_last_lr()[0],
            max_charge_error=drift,
            grad_norm=describe(stacked),
            clip_fraction=float((stacked > 5).double().mean()),
            elapsed=time.perf_counter() - start,
        )
        if global_step % steps == 0:
            if seen != len(d.train):
                raise ValueError("Dropped or repeated examples")
            partial.zero_()
            seen = 0
        checkpoint()
    if global_step != end:
        raise RuntimeError("Wrong final step")
    if not smoke:
        scores, drift, q = evaluate(model, d, w, d.held, True)
        train_final, train_drift, _ = evaluate(model, d, w, d.train)
        atomic_save(
            dict(weights=model.state_dict(), key=key, step=end, arm=arm, labels=d.book["version"]),
            out / "model.pt",
        )
        atomic_save(
            dict(scores=scores, q=q, indices=torch.as_tensor(d.held), drift=drift),
            out / "predictions.pt",
        )
        save_json(
            dict(
                step=end,
                metrics=scores.mean(0).tolist(),
                train_metrics=train_final.mean(0).tolist(),
                train_drift=train_drift,
                drift=drift,
                key=key,
                weights_sha256=sha(out / "model.pt"),
                scores_sha256=sha(out / "predictions.pt"),
            ),
            out / "complete.json",
        )
    return model


def audit_dataset(root):
    training_inputs(root)
    data = read_json(root / "cache/manifest.json")
    limits = {
        "value": 1e-8,
        "gradient": 1e-8,
        "raw_net_drift": 0.05,
        "shell_population": 1e-6,
        "quadrupole_trace": 1e-6,
        "quadrupole_symmetry": 1e-6,
        "fitted_charge": 1e-10,
        "ties": 0,
    }
    if any(not 0 <= data["audit_max"][k] <= v for k, v in limits.items()):
        raise ValueError("Physical target audit failed")
    panel = read_json(root / "qm/panel.json")
    errors = []
    for r in panel["records"]:
        with np.load(root / "qm" / (r["uid"] + "_base.npz")) as qm:
            if str(qm["panel_hash"]) != PANEL:
                raise ValueError("Wrong QM reference")
            p = qm["dipole"]
        a = np.asarray(r["reference"]["q"]) @ np.asarray(r["x"])
        correction = np.array(r["reference"]["mu"]).sum(0)
        errors.append([np.linalg.norm(a + correction - p), np.linalg.norm(a - correction - p)])
    x = np.array(errors)
    if len(x) != 54 or not (x[:, 0].mean() < 0.005 and x[:, 1].mean() > 10 * x[:, 0].mean()):
        raise ValueError("QM sign test failed")
    return dict(n=len(x), error_eA=x.mean(0).tolist(), max_error_eA=x.max(0).tolist())


def check_restart(saved, model, dataset, weights, ids, evaluation=evaluate):
    """The reloaded checkpoint must reproduce validation before any further step."""
    model.load_state_dict(saved["weights"])
    values = evaluation(model, dataset, weights, ids)[0].mean(0)
    return values


def calibrate(root, d, config, folder):
    arm = config["arm"]
    key = fingerprint(config)
    folder.mkdir(parents=True, exist_ok=True)
    save_json(config, folder / "config.json")
    model, w, _, _ = fresh(d, arm)
    checks = reference_checks(model, d, w)
    print("parity passed", flush=True)
    save_json(checks, folder / "parity.json")
    learn = run_overfit(model, d, w, 4096)
    save_json(learn, folder / "overfit.json")
    speed = benchmark(model, d, w)
    save_json(speed, folder / "performance.json")
    fit(d, arm, key, folder / "smoke", 120, smoke=True)
    save_json(dict(key=key, arm=arm, steps=120, pid=os.getpid()), folder / "resume_point.json")


def sign(root, d, config, folder):
    arm = config["arm"]
    key = fingerprint(config)
    pending = read_json(folder / "resume_point.json")
    if (
        pending["key"] != key
        or pending["pid"] == os.getpid()
        or fingerprint(read_json(folder / "config.json")) != key
    ):
        raise ValueError("Use a fresh process for recovery on original configuration")
    path = folder / "smoke"
    saved = load_weights(path / "last.pt", "cpu")
    if saved["step"] != 120 or saved["key"] != key or not saved["smoke"]:
        raise ValueError("invalid checkpoint")
    net, w, _, _ = fresh(d, arm)
    actual = check_restart(saved, net, d, w, d.held[:512])
    log = read_json_lines(path / "metrics.jsonl")
    original = torch.tensor(log[-1]["val"], dtype=torch.float64)
    torch.testing.assert_close(actual, original, rtol=1e-9, atol=1e-9)
    restored = fit(d, arm, key, path, 180, resume=True, smoke=True)
    rows = read_json_lines(path / "metrics.jsonl")
    if [r["step"] for r in rows] != [0, 120, 180] or not all(
        a > b for a, b in zip(rows[0]["val"][:2], rows[-1]["val"][:2], strict=True)
    ):
        raise ValueError("Unsuccessful recovery smoke")
    # A partial write must not invalidate the last saved checkpoint.
    (path / "last.tmp").write_bytes(b"incomplete")
    saved = load_weights(path / "last.pt", "cpu")
    if saved["step"] != 180 or not torch.isfinite(flat(restored)).all():
        raise ValueError("Bad atomic checkpoint")
    (path / "last.tmp").unlink()
    physical = audit_dataset(root)
    files = [
        "config.json",
        "parity.json",
        "overfit.json",
        "performance.json",
        "smoke/metrics.jsonl",
        "resume_point.json",
    ]
    report = dict(
        decision="GO",
        scope=f"R138 diagnostic {arm} only",
        key=key,
        physical_check=physical,
        evidence={name: sha(folder / name) for name in files},
        recovery=[120, 180],
        restored_eval_difference=float((original - actual).abs().max()),
    )
    save_json(report, folder / "signoff.json")
    print("verified", arm, key, flush=True)


def require_go(config, folder):
    report = read_json(folder / "signoff.json")
    if report["decision"] != "GO" or report["key"] != fingerprint(config):
        raise ValueError("Missing or stale calibration")
    for name, digest in report["evidence"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Changed evidence {name}")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["calibrate", "recover", "train", "resume"])
    cli.add_argument("arms", nargs="+", choices=["e1", "e2"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument("--cache", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    root = args.root.resolve()
    device = torch.device(args.device)
    configs = [configuration(root, device, arm) for arm in args.arms]
    start = time.perf_counter()
    cache = args.cache or root / "cache"
    if sha(cache / "manifest.json") != NATIVE_CACHE:
        raise ValueError("Cache mismatch")
    d = Dataset(cache, device)
    print("load", time.perf_counter() - start, configs[0]["accelerator"], flush=True)
    for config in configs:
        arm = config["arm"]
        folder = root / "calibration" / arm
        if args.action == "calibrate":
            calibrate(root, d, config, folder)
        elif args.action == "recover":
            sign(root, d, config, folder)
        else:
            require_go(config, folder)
            out = root / "runs" / arm
            fit(
                d,
                arm,
                fingerprint(config),
                out,
                EPOCHS * ((len(d.train) + BATCH - 1) // BATCH),
                resume=args.action == "resume",
            )


if __name__ == "__main__":
    main()
