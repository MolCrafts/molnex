"""Fixed-64 bounded permanent-head calibration, including an oracle for tied moments."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from axes import local_components
from network import group_mean
from packed import caps
from permanent import WEIGHTS, DensityDataset, Permanent, objective, scores
from train import atomic_save, save_json
from verification import describe, sync


def oracle_table(net, b):
    def avg(x):
        return group_mean(x, b["equivalent"], b["count"])

    # This oracle uses tied MBIS averages, and is indicative rather than optimal.
    coeff = local_components(b["mu"], b["theta"], b["axes"], b["frame_mask"])
    q = avg(b["q"])
    drift = q.new_zeros(len(b["n"])).index_add(0, b["owner"], (q - b["formal"]) * b["mask"])
    q = q - (drift / b["n"].clamp_min(1))[b["owner"]]
    z = b["z"]
    core = net.prior[z]
    last = b["shell_count"] - 1
    outer = last[:, None] == net.order
    inner = last[:, None] > net.order
    pop = core[:, :, 0] * inner
    pop = pop + outer * (z - pop.sum(1) - q)[:, None]
    width = torch.where(outer, avg(b["width"].log()).exp(), core[:, :, 1])
    return dict(charge=q, coefficients=avg(coeff), shell_population=pop, shell_inverse_width=width)


def overfit(d, folder, steps=2048, lr=0.001, clip=5.0):
    torch.manual_seed(137)
    ids = d.train[:64]
    b = d.batch(d.indices(ids, 64), caps(d.sizes[ids].sum(0)))
    model = Permanent(d.prior).double().to(d.device)
    w = torch.tensor(WEIGHTS, dtype=torch.float64, device=d.device)
    reference = scores(b, oracle_table(model, b)).mean(0).tolist()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    trace = []
    norms = []
    sync(d.device)
    start = time.perf_counter()
    print("tied MBIS reference", reference, flush=True)
    for i in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, v, p = objective(model, b, w)
        if i in (0, 1, 10, 50, 100, 200, 300, 500, 1000, 1500, steps // 2, steps):
            stat = dict(
                step=i,
                loss=loss.item(),
                scores=v.detach().mean(0).tolist(),
                valence_min=float(p["valence"].detach()[b["mask"]].min()),
                elapsed=time.perf_counter() - start,
            )
            trace.append(stat)
            print(stat, flush=True)
        if i == steps:
            break
        loss.backward()
        norms.append(
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        )
        opt.step()
        sched.step()
    norms = torch.stack(norms)
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(
        lr=lr,
        clip=clip,
        steps=steps,
        trace=trace,
        reference=reference,
        grad=describe(norms),
        clip_fraction=float((norms > clip).double().mean()),
    )
    save_json(record, folder / "overfit.json")
    atomic_save(
        dict(weights=model.state_dict(), prior=d.prior, calibration_only=True), folder / "tiny.pt"
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clip", type=float, default=5.0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    overfit(DensityDataset(args.root, "cpu"), args.folder, args.steps, args.lr, args.clip)
