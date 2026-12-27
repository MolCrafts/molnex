"""Train only the global ionic charge correction on the locked B5x split."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from density_batches import benchmark, epoch
from ion_model import ION_PANEL, PARENT, IonicPermanent
from packed import sha
from permanent import METRICS, WEIGHTS, objective
from reference import VERSION
from train import (
    SEED,
    atomic_save,
    audit_dataset,
    fingerprint,
    load_weights,
    read_json,
    read_json_lines,
    record,
    require_go,
    save_json,
)
from train_expanded import Expanded, configuration
from train_permanent import CAPACITY, CLIP, LR, WARMUP, evaluate
from verification import describe
from verify_ion import parity, tiny

EPOCHS = 16
ACTIVE = (*WEIGHTS[:3], 0.0, 0.0, 0.0, 0.0)


def configure(root, device):
    cfg = configuration(root, device)
    for name in (
        "ion_model.py",
        "verify_ion.py",
        "train_ion.py",
        "ion_panel.py",
        "ion_reference.py",
    ):
        cfg["code"][name] = sha(Path(__file__).with_name(name))
    if sha(root / "ion_qm/panel.json") != ION_PANEL or sha(root / "runs/b5x/model.pt") != PARENT:
        raise ValueError("Changed parent or reserved panel")
    cfg.update(
        arm="b6",
        experiment="frozen-b5x-ions",
        parent=PARENT,
        ion_panel=ION_PANEL,
        epochs=EPOCHS,
        weights=dict(zip(METRICS, ACTIVE, strict=True)),
        train_count=54921,
        validation_count=2193,
        frozen_parameters=1004578,
        trainable_parameters=67488,
        steps_of_mixing=8,
        context_width=32,
        correction_width=128,
    )
    return cfg


def dataset(path, device):
    d = Expanded(path, device)
    ion = (d.data["net"] != 0).cpu().numpy()
    d.neutral = d.train[~ion[d.train]]
    d.train = d.train[ion[d.train]]
    d.ions = d.held[ion[d.held]]
    if len(d.train) != 54921 or len(d.ions) != 2193 or len(d.neutral) != 285802:
        raise ValueError("Wrong subpopulation")
    return d


def fresh(state, d):
    torch.manual_seed(SEED)
    net = IonicPermanent.start(state).to(d.device)
    if sum(p.numel() for p in net.parameters() if p.requires_grad) != 67488:
        raise ValueError("Wrong active weights")
    return net, torch.tensor(ACTIVE, dtype=torch.double, device=d.device)


def fit(d, state, key, folder, *, smoke=False, resume=False):
    folder.mkdir(parents=True, exist_ok=True)
    net, w = fresh(state, d)
    opt = torch.optim.AdamW(net.correction.parameters(), lr=LR)
    counts = np.cumsum([0] + [len(epoch(d, i, CAPACITY)[0]) for i in range(EPOCHS)]).tolist()

    def scale(i):
        if i < WARMUP:
            return 0.1 + 0.9 * i / WARMUP
        return 0.01 + 0.99 * (0.5 + 0.5 * math.cos(math.pi * (i - WARMUP) / (counts[-1] - WARMUP)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    stop = (320 if resume else 160) if smoke else counts[-1]
    last = folder / "last.pt"
    step = seen = 0
    partial = torch.zeros_like(w)
    ids = d.ions
    # Compare a common set of training examples across the two processes.
    probe = np.random.default_rng(SEED).permutation(d.train)[:2048]

    def signal():
        if not smoke:
            return None
        return float(evaluate(net, d, w, probe)[0].mean(0) @ w.cpu())

    if resume:
        ck = load_weights(last, "cpu")
        if ck["key"] != key or ck["counts"] != counts or ck["smoke"] != smoke:
            raise ValueError("Invalid resume")
        net.correction.load_state_dict(ck["correction"])
        opt.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        step, seen, partial = ck["step"], ck["seen"], ck["partial"].to(d.device)
        if not 0 < step < stop or step != schedule.last_epoch:
            raise ValueError("Resume index mismatch")
        if smoke:
            before = read_json_lines(folder / "metrics.jsonl")[-1]
            expected = torch.tensor(before["val"], dtype=torch.double)
            actual = evaluate(net, d, w, ids)[0].mean(0)
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
            save_json(
                dict(step=step, diff=(actual - expected).abs().max().item()),
                folder / "restored.json",
            )
    elif last.exists() or (folder / "metrics.jsonl").exists():
        raise FileExistsError(folder)
    else:
        val, drift, minpop, _ = evaluate(net, d, w, ids)
        record(
            folder,
            step=0,
            val=val.mean(0).tolist(),
            drift=drift,
            valence_min=minpop,
            probe_loss=signal(),
        )
    start = time.perf_counter()
    for ep in range(EPOCHS):
        if step >= counts[ep + 1] or step >= stop:
            continue
        slots, lengths, _, cap = epoch(d, ep, CAPACITY)
        loader = torch.as_tensor(slots, device=d.device)
        begin = step - counts[ep]
        if seen != int(lengths[:begin].sum()) or len(slots) != counts[ep + 1] - counts[ep]:
            raise ValueError("Changed order")
        norms = []
        for j in range(begin, len(slots)):
            batch = d.batch(loader[j], cap)
            opt.zero_grad(set_to_none=True)
            loss, values, _ = objective(net, batch, w)
            loss.backward()
            norms.append(
                torch.nn.utils.clip_grad_norm_(
                    net.correction.parameters(), CLIP, error_if_nonfinite=True
                )
            )
            opt.step()
            schedule.step()
            n = int(lengths[j])
            partial += values.detach()[:n].sum(0)
            seen += n
            step += 1
            if step == stop:
                break
        val, drift, minpop, _ = evaluate(net, d, w, ids)
        net.assert_parent(state["weights"])
        if minpop <= 0:
            raise ValueError("Nonphysical population")
        grad = torch.stack(norms)
        record(
            folder,
            step=step,
            epoch=ep + 1,
            probe_loss=signal(),
            train=(partial / seen).tolist(),
            seen=seen,
            val=val.mean(0).tolist(),
            val_p90=val.quantile(0.9, dim=0).tolist(),
            drift=drift,
            valence_min=minpop,
            grad_norm=describe(grad),
            clip_fraction=(grad > CLIP).double().mean().item(),
            lr=schedule.get_last_lr()[0],
            elapsed=time.perf_counter() - start,
        )
        if step == counts[ep + 1]:
            if seen != len(d.train):
                raise ValueError("Missed training data")
            partial.zero_()
            seen = 0
        atomic_save(
            dict(
                key=key,
                step=step,
                smoke=smoke,
                counts=counts,
                seen=seen,
                partial=partial,
                correction=net.correction.state_dict(),
                optimizer=opt.state_dict(),
                schedule=schedule.state_dict(),
            ),
            last,
        )
    if step != stop:
        raise ValueError("Missing updates")
    if smoke:
        return
    held, drift, pop, tables = evaluate(net, d, w, d.held, save_tables=True)
    train, train_drift, train_pop, _ = evaluate(net, d, w, d.train)
    if min(pop, train_pop) <= 0:
        raise ValueError("Invalid final population")
    net.assert_parent(state["weights"])
    atomic_save(
        dict(
            weights=net.state_dict(),
            prior=d.prior,
            key=key,
            step=step,
            arm="b6",
            labels=VERSION,
            parent=PARENT,
        ),
        folder / "model.pt",
    )
    atomic_save(
        dict(scores=held, indices=torch.as_tensor(d.held), drift=drift, tables=tables),
        folder / "predictions.pt",
    )
    save_json(
        dict(
            key=key,
            step=step,
            parent=PARENT,
            metrics=held.mean(0).tolist(),
            metric_names=METRICS,
            drift=drift,
            valence_min=pop,
            train_metrics=train.mean(0).tolist(),
            train_drift=train_drift,
            train_valence_min=train_pop,
            ionic_holdout=val.mean(0).tolist(),
            weights_sha256=sha(folder / "model.pt"),
            scores_sha256=sha(folder / "predictions.pt"),
        ),
        folder / "complete.json",
    )


def calibrate(d, state, config, folder):
    folder.mkdir(parents=True, exist_ok=False)
    save_json(config, folder / "config.json")
    model, w = fresh(state, d)
    save_json(parity(model, d, w, CLIP, state["weights"]), folder / "parity.json")
    print("parity checked", flush=True)
    small = tiny(model, d, w, CLIP)
    save_json(small, folder / "overfit.json")
    first, end = small["trace"][0], small["trace"][-1]
    if end["loss"] > 0.9 * first["loss"] or any(
        end["scores"][i] >= first["scores"][i] for i in [0, 1]
    ):
        raise ValueError("Tiny ion fit failed")
    save_json(benchmark(model, d, w, CLIP), folder / "performance.json")
    key = fingerprint(config)
    fit(d, state, key, folder / "smoke", smoke=True)
    save_json(dict(pid=os.getpid(), key=key), folder / "resume_point.json")


def recover(root, d, state, config, folder):
    point = read_json(folder / "resume_point.json")
    key = fingerprint(config)
    if (
        point["pid"] == os.getpid()
        or point["key"] != key
        or fingerprint(read_json(folder / "config.json")) != key
    ):
        raise ValueError("Incompatible restart")
    run = folder / "smoke"
    fit(d, state, key, run, smoke=True, resume=True)
    history = read_json_lines(run / "metrics.jsonl")
    if [item["step"] for item in history] != [0, 160, 320] or not history[-1][
        "probe_loss"
    ] < history[0]["probe_loss"]:
        raise ValueError("No smoke improvement")
    (run / "last.tmp").write_bytes(b"incomplete")
    if load_weights(run / "last.pt", "cpu")["step"] != 320:
        raise ValueError("Failed atomic recovery")
    (run / "last.tmp").unlink()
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
            scope="Frozen B5x ionic correction only",
            key=key,
            physical_check=audit_dataset(root),
            evidence={k: sha(folder / k) for k in files},
        ),
        folder / "signoff.json",
    )
    print("verified b6", key, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("calibrate", "recover", "train", "resume"))
    p.add_argument("--stage", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    cfg = configure(root, device)
    folder = root / "calibration/b6"
    if args.action in ("train", "resume"):
        require_go(cfg, folder)
    state = load_weights(root / "runs/b5x/model.pt", "cpu")
    start = time.perf_counter()
    d = dataset(args.stage or root, device)
    print("loaded ions", len(d.train), len(d.ions), time.perf_counter() - start, flush=True)
    if args.action == "calibrate":
        calibrate(d, state, cfg, folder)
    elif args.action == "recover":
        recover(root, d, state, cfg, folder)
    else:
        fit(d, state, fingerprint(cfg), root / "runs/b6", resume=args.action == "resume")


if __name__ == "__main__":
    main()
