"""A100 joint fine-tuning on static molecule batches with exact restart order."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from density_batches import epoch, plan
from medium.model import Medium
from medium.objective import METRICS, WEIGHTS, objective
from packed import sha
from reference import VERSION
from train import SEED, atomic_save, fingerprint, load_weights, read_json_lines, save_json
from verification import describe

EPOCHS = 8
CLIP = 10.0
LR = 0.00010
WARMUP = 256
SMOKE = 256
INTERVAL = 512
CHECKPOINT = 2048
FROZEN = {
    "b5all": "dfb7eb9dba28ca47025874c2dea3e5cb7c5c18752d48ddbaafa2f462bd1e2659",
    "b7s": "e48ae82822c07753494e5053ca32d11e26cdb1d9bcb2942f7bded494d4463997",
}


def priors(root):
    data = []
    for k, h in FROZEN.items():
        path = root / "runs" / k / "model.pt"
        if sha(path) != h:
            raise ValueError(f"Unrecognized frozen weights {k}")
        ck = load_weights(path, "cpu")
        if ck["labels"] != VERSION or ck["step"] != {"b5all": 592541, "b7s": 148136}[k]:
            raise ValueError(k)
        data.append(ck["weights"])
    return data


def fresh(parents, device):
    torch.manual_seed(SEED)
    net = Medium().double()
    net.restore_parents(*parents)
    net = net.to(device)
    return net, torch.tensor(WEIGHTS, dtype=torch.double, device=device)


def frozen_signature(net):
    floating = {k for k, p in net.named_parameters() if p.requires_grad}
    digest = hashlib.sha256()
    for name, p in sorted(net.state_dict().items()):
        if name not in floating:
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def rate(i, total):
    if i < WARMUP:
        return 0.05 + 0.95 * i / WARMUP
    return 0.01 + 0.99 * (0.5 + 0.5 * math.cos(math.pi * (i - WARMUP) / (total - WARMUP)))


def optimizer(net):
    group = net.trainable()
    return torch.optim.AdamW(group, lr=LR, weight_decay=0.01, fused=group[0].is_cuda)


def update(net, b, w, opt):
    opt.zero_grad(set_to_none=True)
    loss, v, _ = objective(net, b, w)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        opt.param_groups[0]["params"], CLIP, error_if_nonfinite=True
    )
    opt.step()
    return loss.detach(), v.detach(), norm


@torch.no_grad()
def evaluate(net, d, w, ids, capacity):
    slots, lengths, _, cap = plan(d, ids, capacity)
    loader = torch.as_tensor(slots, device=d.device)
    values = []
    errors = []
    charges = []
    minimum = []
    means = []
    for row, n in zip(loader, lengths, strict=True):
        b = d.batch(row, cap)
        loss, v, out = objective(net, b, w)
        values.append(v[:n])
        means.append(loss * n)
        live = b["mask"]
        for q in (out["physical"]["charge"], out["effective"]):
            total = q.new_zeros(len(row)).index_add_(0, b["owner"], q * live)
            errors.append((total - b["net"]).abs().max())
            charges.append((q * live).abs().max())
        minimum.append(out["physical"]["valence"].masked_fill(~live, torch.inf).min())
    all_values = torch.cat(values).cpu()
    drift = float(torch.stack(errors).max())
    low = float(torch.stack(minimum).min())
    peak = float(torch.stack(charges).max())
    if (
        all_values.shape != (len(ids), len(METRICS))
        or not torch.isfinite(all_values).all()
        or not (drift < 1e-10 and low > 0 and math.isfinite(peak))
    ):
        raise ValueError(("Invalid physical output", drift, low, peak))
    summary = dict(
        val=all_values.mean(0).tolist(),
        val_p90=all_values.quantile(0.9, dim=0).tolist(),
        val_max=all_values.max(0).values.tolist(),
        score=float(all_values.mean(0) @ w.cpu()),
        mean_batch_objective=float(torch.stack(means).sum() / len(ids)),
        drift=drift,
        min_valence=low,
        max_charge=peak,
    )
    return summary, all_values


def publish(path, records):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in records))
    os.replace(tmp, path)
    last = records[-1]
    print(
        "epoch validation",
        last["step"],
        last["score"],
        last["val"],
        last.get("probe_loss"),
        flush=True,
    )


class Run:
    def __init__(self, d, parents, cfg, folder, samples, *, smoke=False):
        self.data = d
        self.device = d.device
        self.model, self.weights = fresh(parents, self.device)
        self.saved = frozen_signature(self.model)
        self.cap = cfg["batch"]["atom_cap"]
        self.key = fingerprint(cfg)
        self.samples = samples
        self.folder = folder
        self.smoke = smoke
        self.cfg = cfg
        self.counts = np.cumsum([0] + cfg["steps_by_epoch"]).tolist()
        self.opt = optimizer(self.model)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda i: rate(i, self.counts[-1]))
        self.step = 0
        self.seen = 0
        self.partial = torch.zeros_like(self.weights)
        self.grad = self.weights.new_zeros(max(cfg["steps_by_epoch"]))
        self.history = []
        self.elapsed = 0.0
        self.probe = np.random.default_rng(SEED).permutation(d.train)[:8192]
        self.log = self.folder / "metrics.jsonl"
        self.last = self.folder / "last.pt"

    def measure(self):
        stats, _ = evaluate(self.model, self.data, self.weights, self.data.held, self.cap)
        if self.smoke:
            probe, _ = evaluate(self.model, self.data, self.weights, self.probe, self.cap)
            stats["probe_loss"] = probe["score"]
        return stats

    def checkpoint(self):
        if self.saved != frozen_signature(self.model):
            raise ValueError("Frozen weights changed")
        atomic_save(
            dict(
                key=self.key,
                counts=self.counts,
                smoke=self.smoke,
                step=self.step,
                seen=self.seen,
                partial=self.partial,
                gradients=self.grad,
                weights=self.model.state_dict(),
                optimizer=self.opt.state_dict(),
                schedule=self.sched.state_dict(),
                history=self.history,
                elapsed=self.elapsed + time.perf_counter() - self.start,
            ),
            self.last,
        )

    def restore(self):
        ck = load_weights(self.last, "cpu")
        if ck["key"] != self.key or ck["counts"] != self.counts or ck["smoke"] != self.smoke:
            raise ValueError("Resume configuration mismatch")
        self.model.load_state_dict(ck["weights"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["schedule"])
        self.step, self.seen = ck["step"], ck["seen"]
        self.elapsed, self.history = ck["elapsed"], ck["history"]
        self.partial, self.grad = ck["partial"].to(self.device), ck["gradients"].to(self.device)
        if (
            self.saved != frozen_signature(self.model)
            or not 0 < self.step <= self.counts[-1]
            or self.step != self.sched.last_epoch
            or self.history[-1]["step"] > self.step
            or not math.isclose(
                self.opt.param_groups[0]["lr"], LR * rate(self.step, self.counts[-1]), rel_tol=1e-12
            )
            or any(int(s["step"].item()) != self.step for s in self.opt.state.values())
        ):
            raise ValueError("Resume optimizer or scheduler mismatch")
        if self.smoke:
            if self.step != SMOKE or self.history != read_json_lines(self.log):
                raise ValueError("Wrong smoke checkpoint")
            expected = self.history[-1]
            now = self.measure()
            deviation = max(
                abs(a - b)
                for a, b in zip(
                    expected["val"] + [expected["probe_loss"]],
                    now["val"] + [now["probe_loss"]],
                    strict=True,
                )
            )
            if not deviation < 1e-9:
                raise ValueError("Restored predictions changed")
            save_json(
                dict(step=self.step, max_error=deviation, lr=self.sched.get_last_lr()[0]),
                self.folder / "restored.json",
            )
        else:
            publish(self.log, self.history)

    def fit(self, *, resume=False):
        d = self.data
        self.folder.mkdir(parents=True, exist_ok=True)
        if (self.folder / "complete.json").exists():
            raise FileExistsError(self.folder)
        if resume:
            self.restore()
        elif self.last.exists() or self.log.exists():
            raise FileExistsError(self.folder)
        else:
            self.history.append(dict(step=0, **self.measure()))
            publish(self.log, self.history)
        self.start = time.perf_counter()
        stop = (2 * SMOKE if resume else SMOKE) if self.smoke else self.counts[-1]
        if self.step > stop:
            raise ValueError("Past planned stop")
        for ep in range(EPOCHS):
            if self.step >= self.counts[ep + 1] or self.step >= stop:
                continue
            slots, lengths, used, caps = epoch(d, ep, self.cap)
            begin = self.step - self.counts[ep]
            if (
                self.seen != int(lengths[:begin].sum())
                or len(slots) != self.counts[ep + 1] - self.counts[ep]
            ):
                raise ValueError("Changed sampling order")
            loader = torch.as_tensor(slots, device=self.device)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            mark = time.time()
            for j in range(begin, len(slots)):
                loss, terms, norm = update(
                    self.model, d.batch(loader[j], caps), self.weights, self.opt
                )
                self.sched.step()
                self.grad[j] = norm
                n = int(lengths[j])
                self.partial += terms[:n].sum(0)
                self.seen += n
                self.step += 1
                if self.step == stop:
                    break
                if self.step % INTERVAL == 0:
                    print(
                        "training",
                        ep + 1,
                        self.step,
                        self.seen,
                        float(loss),
                        float(norm),
                        float(self.partial @ self.weights / self.seen),
                        time.time() - mark,
                        flush=True,
                    )
                if self.step % CHECKPOINT == 0 and self.step < self.counts[ep + 1]:
                    self.checkpoint()
            torch.cuda.synchronize()
            telemetry = self.samples.report(mark, time.time())
            steps = self.step - self.counts[ep]
            n_iter = steps - begin
            training_seconds = telemetry["seconds"]
            peak = torch.cuda.max_memory_allocated()
            if peak > 0.8 * torch.cuda.get_device_properties(0).total_memory:
                raise ValueError("Device headroom is below the designated margin")
            stats = self.measure()
            grad = self.grad[:steps]
            self.history.append(
                dict(
                    step=self.step,
                    epoch=ep + 1,
                    seen=self.seen,
                    train=(self.partial / self.seen).tolist(),
                    grad_norm=describe(grad),
                    clip_fraction=float((grad > CLIP).double().mean()),
                    lr=self.sched.get_last_lr()[0],
                    elapsed=self.elapsed + time.perf_counter() - self.start,
                    device=telemetry,
                    peak_bytes=peak,
                    reserved_bytes=torch.cuda.max_memory_reserved(),
                    data_bytes=self.cfg["resident_bytes"],
                    steps_in_window=n_iter,
                    molecules_per_second=float(lengths[begin:steps].sum() / training_seconds),
                    atoms_per_second=float(used[begin:steps, 0].sum() / training_seconds),
                    **stats,
                )
            )
            if self.step == self.counts[ep + 1]:
                if self.seen != len(d.train):
                    raise ValueError("Missing samples")
                self.partial.zero_()
                self.grad.zero_()
                self.seen = 0
            self.checkpoint()
            publish(self.log, self.history)
            print(
                "progress",
                ep + 1,
                self.step,
                self.history[-1]["molecules_per_second"],
                peak,
                flush=True,
            )
        if self.step != stop:
            raise ValueError("Incomplete steps")
        if self.smoke:
            return
        if (
            self.seen
            or len(self.history) != len(self.counts)
            or any(
                v["step"] != self.counts[j] or v["seen"] != len(d.train)
                for j, v in enumerate(self.history[1:], 1)
            )
        ):
            raise ValueError("Incomplete epochs")
        self.complete()

    def complete(self):
        if self.saved != frozen_signature(self.model):
            raise ValueError("Frozen weights changed")
        stats, values = evaluate(self.model, self.data, self.weights, self.data.held, self.cap)
        if not np.allclose(stats["val"], self.history[-1]["val"], atol=1e-9, rtol=0):
            raise ValueError("Validation replay mismatch")
        head = dict(arm="b8m", labels=VERSION, step=self.step, key=self.key, parents=FROZEN)
        atomic_save(dict(**head, weights=self.model.state_dict()), self.folder / "model.pt")
        atomic_save(
            dict(scores=values, indices=torch.as_tensor(self.data.held)),
            self.folder / "predictions.pt",
        )
        print("full training-set replay", flush=True)
        train_score, _ = evaluate(self.model, self.data, self.weights, self.data.train, self.cap)
        result = dict(
            **head,
            validation=stats,
            train=train_score,
            metric_names=METRICS,
            frozen=self.saved,
            weights_sha256=sha(self.folder / "model.pt"),
            scores_sha256=sha(self.folder / "predictions.pt"),
        )
        save_json(result, self.folder / "complete.json")
        print("complete", self.step, result["weights_sha256"], flush=True)
