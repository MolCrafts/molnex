"""Single GPU fine-tuning of the reference-conformer correction only."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from conditioned.adapter import LIMIT, Conditioned
from conditioned.loss import METRICS, WEIGHTS, objective
from density_batches import epoch, plan
from medium.fit import CHECKPOINT, CLIP, SMOKE, frozen_signature, publish, rate
from medium.model import Medium
from packed import sha
from reference import VERSION
from train import SEED, atomic_save, fingerprint, load_weights, read_json_lines, save_json
from verification import describe

EPOCHS = 4
LR = 0.0005
FROZEN = {"b8m2": "7d3c23ff063f3e698abfaafdf85b65029cdc57fcb1ec7af04050b9cb4ac9566c"}
SCOPE = "b8mg"


def parent_weights(root):
    path = root / "runs/b8m2/model.pt"
    if sha(path) != FROZEN["b8m2"]:
        raise ValueError("Medium parent changed")
    ck = load_weights(path, "cpu")
    if ck["labels"] != VERSION or ck["arm"] != "b8m" or ck["step"] != 36920:
        raise ValueError("Not the audited Medium run")
    return {k: v for k, v in ck["weights"].items() if not k.startswith("physical.")}


def fresh(parent, device):
    torch.manual_seed(SEED)
    net = Medium(profile="effective").double()
    net.load_state_dict(parent, strict=True)
    model = Conditioned(net).double().to(device)
    return model, torch.tensor(WEIGHTS, dtype=torch.double, device=device)


def optimizer(model):
    return torch.optim.AdamW(
        model.trainable(), lr=LR, weight_decay=0.01, fused=next(model.parameters()).is_cuda
    )


def update(model, batch, w, opt):
    opt.zero_grad(set_to_none=True)
    loss, v, _ = objective(model, batch, w)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.trainable(), CLIP, error_if_nonfinite=True)
    opt.step()
    return loss.detach(), v.detach(), grad


def invariant(g, q):
    net = q.new_zeros(len(g["n"])).index_add(0, g["owner"], q * g["mask"])
    order = torch.argsort(g["equivalent"])
    tied = g["equivalent"].index_select(0, order).diff() == 0
    error = (q.index_select(0, order).diff() * tied).abs().max()
    return torch.stack(((net - g["net"]).abs().max(), error, (q * g["mask"]).abs().max()))


@torch.no_grad()
def evaluate(model, d, w, ids, capacity):
    slots, lens, _, caps = plan(d, ids, capacity)
    checks = []
    rows = []
    for row, n in zip(torch.as_tensor(slots, device=d.device), lens, strict=True):
        b = d.batch(row, caps)
        _, v, (q, _) = objective(model, b, w)
        checks.append(invariant(b, q))
        rows.append(v[:n])
    test = torch.stack(checks).amax(0).cpu()
    v = torch.cat(rows).cpu()
    if (
        v.shape != (len(ids), len(METRICS))
        or not torch.isfinite(v).all()
        or not torch.isfinite(test).all()
        or test[:2].amax() > 1e-10
    ):
        raise ValueError("Invalid static charge predictions")
    mean = v.mean(0)
    return dict(
        val=mean.tolist(),
        val_p90=v.quantile(0.9, dim=0).tolist(),
        val_max=v.amax(0).tolist(),
        score=float(mean @ w.cpu()),
        drift=float(test[0]),
        tie=float(test[1]),
        max_charge=float(test[2]),
    ), v


class Run:
    def __init__(self, d, parent, cfg, folder, samples, *, smoke=False):
        if d.sizes[:, 0].max() > LIMIT or d.sizes[:, 0].min() < 1:
            raise ValueError("Unsupported molecule size")
        self.data = d
        self.model, self.weights = fresh(parent, d.device)
        self.seal = frozen_signature(self.model)
        self.folder, self.samples, self.smoke = folder, samples, smoke
        self.log = folder / "metrics.jsonl"
        self.last = folder / "last.pt"
        self.key = fingerprint(cfg)
        self.cap = cfg["batch"]["atom_cap"]
        self.ends = np.cumsum(cfg["steps_by_epoch"]).tolist()
        if len(self.ends) != EPOCHS or self.ends[0] <= 2 * SMOKE:
            raise ValueError("Unexpected epoch schedule")
        self.opt = optimizer(self.model)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda i: rate(i, self.ends[-1]))
        self.probe = np.random.default_rng(SEED).permutation(d.train)[:8192]
        self.step = self.seen = 0
        self.acc = torch.zeros_like(self.weights)
        self.gradient = self.weights.new_zeros(max(cfg["steps_by_epoch"]))
        self.elapsed = 0.0
        self.history = []

    def validate(self):
        row, _ = evaluate(self.model, self.data, self.weights, self.data.held, self.cap)
        if self.smoke:
            row["probe_loss"] = evaluate(self.model, self.data, self.weights, self.probe, self.cap)[
                0
            ]["score"]
        return row

    def save(self):
        if frozen_signature(self.model) != self.seal:
            raise ValueError("Parent parameters changed")
        atomic_save(
            dict(
                key=self.key,
                smoke=self.smoke,
                step=self.step,
                seen=self.seen,
                history=self.history,
                adapter=self.model.adapter.state_dict(),
                opt=self.opt.state_dict(),
                schedule=self.sched.state_dict(),
                acc=self.acc,
                gradient=self.gradient,
                elapsed=self.elapsed + time.monotonic() - self.start,
            ),
            self.last,
        )

    def restore(self):
        ck = load_weights(self.last, "cpu")
        if ck["key"] != self.key or ck["smoke"] != self.smoke:
            raise ValueError("Wrong run")
        self.model.adapter.load_state_dict(ck["adapter"], strict=True)
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["schedule"])
        self.step, self.seen, self.elapsed, self.history = (
            ck["step"],
            ck["seen"],
            ck["elapsed"],
            ck["history"],
        )
        self.acc, self.gradient = (
            ck["acc"].to(self.data.device),
            ck["gradient"].to(self.data.device),
        )
        if (
            not 0 < self.step <= self.ends[-1]
            or self.step != self.sched.last_epoch
            or self.history[-1]["step"] > self.step
            or not math.isclose(
                self.opt.param_groups[0]["lr"], LR * rate(self.step, self.ends[-1]), rel_tol=1e-12
            )
            or len(self.opt.state) != len(self.model.trainable())
            or any(int(t["step"].item()) != self.step for t in self.opt.state.values())
            or frozen_signature(self.model) != self.seal
        ):
            raise ValueError("Checkpoint state changed")
        if self.smoke:
            if self.step != SMOKE or read_json_lines(self.log) != self.history:
                raise ValueError("Unexpected restart")
            before = self.history[-1]
            now = self.validate()
            diff = max(
                abs(a - b)
                for a, b in zip(
                    before["val"] + [before["probe_loss"]],
                    now["val"] + [now["probe_loss"]],
                    strict=True,
                )
            )
            if not diff < 1e-9:
                raise ValueError("Restored predictions changed")
            save_json(
                dict(step=self.step, max_error=diff, lr=self.sched.get_last_lr()[0]),
                self.folder / "restored.json",
            )
        else:
            publish(self.log, self.history)

    def fit(self, *, resume=False):
        self.folder.mkdir(exist_ok=True, parents=True)
        if (self.folder / "complete.json").exists():
            raise FileExistsError(self.folder)
        if resume:
            self.restore()
        elif self.last.exists() or self.log.exists():
            raise FileExistsError(self.folder)
        else:
            self.history.append(dict(step=0, **self.validate()))
            publish(self.log, self.history)
        self.start = time.monotonic()
        stop = (2 * SMOKE if resume else SMOKE) if self.smoke else self.ends[-1]
        for i, end in enumerate(self.ends):
            if self.step >= end or self.step >= stop:
                continue
            slots, lens, used, caps = epoch(self.data, i, self.cap)
            start = self.ends[i - 1] if i else 0
            begin = self.step - start
            finish = min(end, stop) - start
            if len(slots) != end - start or self.seen != int(lens[:begin].sum()):
                raise ValueError("Sampler drift")
            loader = torch.as_tensor(slots, device=self.data.device)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            mark = time.time()
            for j in range(begin, finish):
                loss, v, grad = update(
                    self.model, self.data.batch(loader[j], caps), self.weights, self.opt
                )
                self.sched.step()
                self.gradient[j] = grad
                self.seen += int(lens[j])
                self.acc += v[: lens[j]].sum(0)
                self.step += 1
                if self.step % 512 == 0:
                    print(
                        "training",
                        i + 1,
                        self.step,
                        self.seen,
                        float(loss),
                        float(grad),
                        (self.acc / self.seen).tolist(),
                        time.time() - mark,
                        flush=True,
                    )
                if self.step % CHECKPOINT == 0 and self.step < min(end, stop):
                    self.save()
            torch.cuda.synchronize()
            device = self.samples.report(mark, time.time())
            peak = torch.cuda.max_memory_allocated()
            if peak > 0.8 * torch.cuda.get_device_properties(0).total_memory:
                raise ValueError("Insufficient HBM margin")
            stats = self.validate()
            gradients = self.gradient[:finish]
            self.history.append(
                dict(
                    step=self.step,
                    epoch=i + 1,
                    seen=self.seen,
                    train=(self.acc / self.seen).tolist(),
                    grad_norm=describe(gradients),
                    clip_fraction=float((gradients > CLIP).double().mean()),
                    lr=self.sched.get_last_lr()[0],
                    elapsed=self.elapsed + time.monotonic() - self.start,
                    device=device,
                    peak_bytes=peak,
                    reserved_bytes=torch.cuda.max_memory_reserved(),
                    steps_in_window=finish - begin,
                    molecules_per_second=float(lens[begin:finish].sum() / device["seconds"]),
                    atoms_per_second=float(used[begin:finish, 0].sum() / device["seconds"]),
                    **stats,
                )
            )
            if self.step == end:
                if self.seen != len(self.data.train):
                    raise ValueError("Partial training epoch")
                self.seen = 0
                self.acc.zero_()
                self.gradient.zero_()
            self.save()
            publish(self.log, self.history)
        if self.step != stop:
            raise ValueError("Wrong stopping point")
        if self.smoke:
            return
        if (
            self.seen
            or [m["step"] for m in self.history] != [0, *self.ends]
            or any(m["seen"] != len(self.data.train) for m in self.history[1:])
        ):
            raise ValueError("Incomplete training history")
        stats, v = evaluate(self.model, self.data, self.weights, self.data.held, self.cap)
        np.testing.assert_allclose(stats["val"], self.history[-1]["val"], rtol=0, atol=1e-9)
        header = dict(arm=SCOPE, labels=VERSION, step=self.step, key=self.key, parents=FROZEN)
        atomic_save(
            dict(**header, weights=self.model.adapter.state_dict()), self.folder / "model.pt"
        )
        atomic_save(
            dict(scores=v, indices=torch.as_tensor(self.data.held)), self.folder / "predictions.pt"
        )
        print("full training replay", flush=True)
        result, _ = evaluate(self.model, self.data, self.weights, self.data.train, self.cap)
        out = dict(
            **header,
            train=result,
            validation=stats,
            metric_names=METRICS,
            frozen=self.seal,
            weights_sha256=sha(self.folder / "model.pt"),
            scores_sha256=sha(self.folder / "predictions.pt"),
        )
        save_json(out, self.folder / "complete.json")
        print("complete", self.step, out["weights_sha256"], flush=True)
