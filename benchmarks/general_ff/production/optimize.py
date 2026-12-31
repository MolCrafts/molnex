"""Extend the signed Medium optimizer to the audited 24-epoch R1 order."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from density_batches import epoch
from medium.fit import CHECKPOINT, CLIP, INTERVAL, SMOKE, Run, publish, update
from packed import sha
from production.freeze import ACTIVE, EPOCHS, order_hash
from train import read_json, save_json
from verification import describe


def window_plan(d, plans, ep, capacity, seen, begin):
    slots, lengths, used, caps = epoch(d, ep, capacity)
    if (
        not 0 <= begin < len(slots)
        or seen != int(lengths[:begin].sum())
        or int(lengths.sum()) != len(d.train)
        or order_hash(slots, lengths) != plans[ep]
    ):
        raise ValueError("Wrong batch ordering or checkpoint position")
    return slots, lengths, used, caps


class ProductionRun(Run):
    """Use exactly the same model, compiled operations, optimizer and packing as the pilot.

    Epoch counts, order digests, and per-window recovery are bound to this run.
    A restored partial epoch must retain the original prefix and gradient history.
    """

    def check_state(self):
        net = self.model
        opt = self.opt
        if (
            len(self.data.train) != ACTIVE
            or len(self.counts) != EPOCHS + 1
            or self.counts[-1] != self.cfg["total_steps"]
            or self.step != self.sched.last_epoch
            or (self.step and len(opt.state) != len(net.trainable()))
            or self.partial.shape != self.weights.shape
            or len(self.grad) != max(self.cfg["steps_by_epoch"])
            or not torch.isfinite(self.partial).all()
            or not torch.isfinite(self.grad).all()
        ):
            raise ValueError("Incomplete optimizer or training state")
        if not self.smoke:
            complete = int(np.searchsorted(self.counts, self.step, side="right"))
            if [r["step"] for r in self.history] != self.counts[:complete]:
                raise ValueError("Unexpected epoch history")
            if self.step == self.counts[complete - 1] and (
                self.seen or self.partial.count_nonzero() or self.grad.count_nonzero()
            ):
                raise ValueError("Nonempty epoch accumulator at epoch boundary")

    def window(self, ep, stop):
        d = self.data
        begin = self.step - self.counts[ep]
        slots, lengths, used, caps = window_plan(
            d, self.cfg["order"], ep, self.cap, self.seen, begin
        )
        loader = torch.as_tensor(slots, device=self.device)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        mark = time.time()
        end = min(len(slots), stop - self.counts[ep])
        for j in range(begin, end):
            loss, terms, norm = update(self.model, d.batch(loader[j], caps), self.weights, self.opt)
            self.sched.step()
            self.grad[j] = norm
            n = int(lengths[j])
            self.partial += terms[:n].sum(0)
            self.seen += n
            self.step += 1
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
            if self.step % CHECKPOINT == 0 and j + 1 < end:
                self.checkpoint()
        torch.cuda.synchronize()
        telemetry = self.samples.report(mark, time.time())
        peak = torch.cuda.max_memory_allocated()
        if peak > 0.8 * self.cfg["device_bytes"]:
            raise ValueError("Single-device memory budget exceeded")
        valid = self.measure()
        grad = self.grad[:end]
        mean = self.partial / self.seen
        if (
            not torch.isfinite(mean).all()
            or not torch.isfinite(grad).all()
            or not math.isfinite(valid["score"])
        ):
            raise ValueError("Nonfinite training or validation")
        if not self.smoke and self.seen != ACTIVE:
            raise ValueError("Missing samples")
        self.history.append(
            dict(
                step=self.step,
                epoch=ep + 1,
                seen=self.seen,
                train=mean.tolist(),
                grad_norm=describe(grad),
                clip_fraction=float((grad > CLIP).double().mean()),
                lr=self.sched.get_last_lr()[0],
                elapsed=self.elapsed + time.perf_counter() - self.start,
                device=telemetry,
                peak_bytes=peak,
                reserved_bytes=torch.cuda.max_memory_reserved(),
                data_bytes=self.cfg["resident_bytes"],
                steps_in_window=end - begin,
                window_start=begin,
                order=self.cfg["order"][ep]["order"],
                molecules_per_second=float(lengths[begin:end].sum() / telemetry["seconds"]),
                atoms_per_second=float(used[begin:end, 0].sum() / telemetry["seconds"]),
                **valid,
            )
        )
        if self.step == self.counts[ep + 1]:
            self.partial.zero_()
            self.grad.zero_()
            self.seen = 0
        self.check_state()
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

    def fit(self, *, resume=False):
        self.folder.mkdir(parents=True, exist_ok=True)
        if (self.folder / "complete.json").exists():
            raise FileExistsError(self.folder)
        if resume:
            self.restore()
        else:
            if self.last.exists() or self.log.exists():
                raise FileExistsError(self.folder)
            self.history.append(dict(step=0, **self.measure()))
            publish(self.log, self.history)
        self.check_state()
        self.start = time.perf_counter()
        stop = (2 * SMOKE if resume else SMOKE) if self.smoke else self.counts[-1]
        if self.step > stop:
            raise ValueError("Resume point passed requested end")
        for ep in range(EPOCHS):
            if self.step < min(self.counts[ep + 1], stop):
                self.window(ep, stop)
        if self.step != stop:
            raise ValueError("Incomplete schedule")
        if self.smoke:
            return
        if (
            self.seen
            or len(self.history) != EPOCHS + 1
            or any(
                v["step"] != self.counts[j] or v["seen"] != ACTIVE
                for j, v in enumerate(self.history[1:], 1)
            )
        ):
            raise ValueError("Incomplete training epochs")
        self.complete()
        # No ranking of independent structures is allowed to select this checkpoint.
        result = read_json(self.folder / "complete.json")
        best = min(self.history[1:], key=lambda x: x["score"])
        save_json(
            dict(
                key=self.key,
                step=self.step,
                total_molecules=EPOCHS * ACTIVE,
                criterion="pre-registered terminal step",
                best_monitor=dict(step=best["step"], score=best["score"]),
                final=self.history[-1]["score"],
                weights=result["weights_sha256"],
                trace=sha(self.log),
            ),
            self.folder / "terminal.json",
        )
