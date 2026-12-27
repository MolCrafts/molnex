"""Train one model on the C1/C5 dimers and score the dev set. CPU or one GPU."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from data import SYSTEMS, Framer, load, streams, train_stats
from metrics import evaluate
from models import build

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--model", default="mace")
p.add_argument("--cfg", default="{}", help="JSON model kwargs")
p.add_argument("--epochs", type=int, default=120)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--we", type=float, default=0.1, help="energy weight (per-dimer eV^2)")
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--device", default="cpu")
p.add_argument("--limit", type=int, default=0, help="train frames per system (0 = all)")
p.add_argument("--eval-every", type=int, default=10)
p.add_argument("--pool", action="store_true", help="train on the pooled open blocks")
p.add_argument("--wdip", type=float, default=0.0, help="loss weight of the dipole of the model's charges and atomic dipoles against the QM dipole [e Å] (0 = off; needs --pool)")
p.add_argument("--mono", type=float, default=0.0, help="loss weight of in-place monomer frames (0 = off)")
p.add_argument("--resume", action="store_true", help="continue from runs/NAME/state.pt when it exists")
p.add_argument("--init", help="warm start: EMA weights of this run (optimizer state is not carried)")
p.add_argument("--fit-offset", action="store_true", help="least-squares per-species energy origin before training (models with an `offset` parameter)")
p.add_argument("--start-epoch", type=int, default=0, help="with --init: enter the schedule after this epoch")
a = p.parse_args()

torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
dev = torch.device(a.device)
shift, scale = train_stats()
model = build(a.model, json.loads(a.cfg), shift=shift, scale=scale).to(dev)
if a.init:
    model.load_state_dict(torch.load(Path(__file__).parent / "runs" / a.init / "ema.pt", map_location="cpu", weights_only=True)["state"])
ema = copy.deepcopy(model).requires_grad_(False)
nparam = sum(q.numel() for q in model.parameters() if q.requires_grad)
data = streams(dev, pool=a.pool, mono=a.mono > 0, limit=a.limit)
framer = {s: Framer(d["z"], typed=json.loads(a.cfg).get("roles", False)) for s, d in data.items()}
dimer_framer = {s: framer[f"C{s}"] for s in SYSTEMS}
if a.fit_offset and not a.init:
    rows, rhs = [], []
    for s, d in data.items():
        x = d["x"][:256]
        with torch.enable_grad():
            e = model(framer[s](x))["graphs", "energy"].detach()
        zc = framer[s](x[:1])["atoms", "Z"].reshape(-1)
        rows.append(torch.bincount(zc, minlength=model.offset.numel()).to(torch.float64))
        rhs.append((d["E"][:256].mean() - e.double().mean()).cpu())
    sol = torch.linalg.pinv(torch.stack(rows).cpu()) @ torch.stack(rhs).to(torch.float64)  # minimum-norm solution
    with torch.no_grad():
        model.offset += sol.to(model.offset)
    print("offset", [round(v, 3) for v in sol.tolist()], flush=True)
for s in ("A1", "MeOH"):
    if s in data:
        data[s]["w"] = a.mono
steps_per_epoch = sum(d["E"].numel() // a.batch for d in data.values())
total = a.epochs * steps_per_epoch
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
warm = max(1, int(0.03 * total))
first = a.start_epoch * steps_per_epoch  # schedule position of the first step taken here
rewarm = 500 if a.init else 0  # the optimizer moments start empty after a warm start


def lr_factor(t):
    t += first
    base = (t + 1) / warm if t < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (t - warm) / (total - warm)))
    return base * min(1.0, (t - first + 1) / rewarm) if rewarm else base


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)


def predict_with(m):
    def f(s, x):
        with torch.enable_grad():
            out = m(dimer_framer[s](x))
        return out["graphs", "energy"].detach(), out["atoms", "forces"].detach().reshape(x.shape)

    return f


def save(path):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": a.model, "cfg": json.loads(a.cfg), "shift": shift, "scale": scale, "state": ema.state_dict()}, tmp)
    tmp.replace(path)


out = Path(__file__).parent / "runs" / a.name
out.mkdir(parents=True, exist_ok=True)
log = {"args": vars(a), "params": nparam, "history": []}
print(f"{a.name}: {nparam} params, {total} steps", flush=True)
g = torch.Generator().manual_seed(a.seed)
t0, step, begin = time.time(), first, a.start_epoch + 1
state = out / "state.pt"
if a.resume and state.exists():
    ck = torch.load(state, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    g.set_state(ck["rng"].cpu())
    log, step, begin, t0 = ck["log"], ck["step"], ck["epoch"] + 1, time.time() - ck["sec"]
    print(f"resumed after epoch {ck['epoch']}", flush=True)


def checkpoint(epoch):
    tmp = state.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "rng": g.get_state(), "log": log, "step": step, "epoch": epoch, "sec": time.time() - t0}, tmp)
    tmp.replace(state)


for epoch in range(begin, a.epochs + 1):
    model.train()
    order = []
    for s, d in data.items():
        perm = torch.randperm(d["E"].numel(), generator=g).to(dev)
        order += [(s, perm[k : k + a.batch]) for k in range(0, perm.numel() - a.batch + 1, a.batch)]
    order = [order[i] for i in torch.randperm(len(order), generator=g)]
    run_f = 0.0
    for s, idx in order:
        d = data[s]
        res = model(framer[s](d["x"][idx]))
        f = res["atoms", "forces"].reshape(-1, d["z"].numel(), 3)
        e = res["graphs", "energy"]
        lf = ((f - d["F"][idx].to(f.dtype)) ** 2).mean()
        le = ((e - d["E"][idx].to(e.dtype)) ** 2).mean()
        loss = lf + a.we * le
        if a.wdip > 0:
            x = d["x"][idx]
            q = res["atoms", "charge"].reshape(x.shape[0], -1)
            mom = (q[..., None] * (x - x.mean(1, keepdim=True))).sum(1) + res["atoms", "dipole"].reshape(x.shape).sum(1)
            loss = loss + a.wdip * ((mom - d["D"][idx]) ** 2).mean()
        loss = loss * d["w"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        step += 1
        decay = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - decay)
        run_f += lf.item()
    if epoch % a.eval_every == 0 or epoch == a.epochs:
        ema.eval()
        m = evaluate(predict_with(ema), "dev", dev)
        row = {"epoch": epoch, "train_F": (run_f / len(order)) ** 0.5, "sec": time.time() - t0, **m}
        log["history"].append(row)
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1))
        save(out / "ema.pt")  # every evaluation, so an expiring allocation loses at most one interval
    checkpoint(epoch)  # every epoch: a stopped allocation loses at most one
save(out / "ema.pt")
log["stress"] = evaluate(predict_with(ema), "stress", dev)
(out / "log.json").write_text(json.dumps(log, indent=1))
print("stress", json.dumps(log["stress"]), flush=True)
