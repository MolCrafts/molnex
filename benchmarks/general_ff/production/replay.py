"""Read an atomic checkpoint copy on CPU without publishing into the live run."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from medium.fit import LR, priors, rate
from packed import sha
from production.control import STRUCTURE, read_plan, release
from production.freeze import TRIAL, architecture, screened
from production.optimize import ProductionRun, window_plan
from train import fingerprint, read_json, read_json_lines, save_json


def partitions(root):
    _, plan = read_plan(root)
    folder = root / "resident"
    arrays = read_json(folder / "manifest.json")["fields"]

    def read(name):
        item = arrays[name]
        p = folder / (name + ".bin")
        if p.stat().st_size != item["bytes"] or sha(p) != item["sha256"]:
            raise ValueError("Corrupt split table")
        return np.memmap(p, dtype=item["dtype"], mode="r", shape=tuple(item["shape"]))

    d = SimpleNamespace(
        device=torch.device("cpu"), train=read("train"), held=read("held"), sizes=read("sizes")
    )
    d.train = screened(d, plan)
    d.sentinel = len(d.sizes)
    return d


def review_copy(root, local, job, *, terminal=False):
    signed = release(root, job)
    cfg = read_json(root / "calibration" / TRIAL / "config.json")
    if signed["key"] != fingerprint(cfg):
        raise ValueError("Unreviewed configuration")
    run = root / "runs" / TRIAL
    d = partitions(root)
    with tempfile.TemporaryDirectory(dir=local) as directory:
        scratch = Path(directory)
        shutil.copyfile(run / "last.pt", scratch / "last.pt")
        check = ProductionRun(d, priors(root), cfg, scratch, None)
        check.restore()
        check.check_state()
        if not 0 < check.step <= signed["steps"] or len(check.history) > len(check.counts):
            raise ValueError("Training position mismatch")
        prefix = read_json_lines(run / "metrics.jsonl")
        if prefix[: len(check.history)] != check.history:
            raise ValueError("Epoch trace is not a prefix of the public trace")
        if fingerprint(architecture(check.model, cfg)) != STRUCTURE:
            raise ValueError("Different trained structure")
        if any(not torch.isfinite(v).all() for v in check.model.state_dict().values()):
            raise ValueError("Nonfinite weights")
        for param, item in check.opt.state.items():
            for k in ("exp_avg", "exp_avg_sq"):
                values = item[k]
                if values.shape != param.shape or not torch.isfinite(values).all():
                    raise ValueError("Invalid AdamW moments")
            if torch.any(item["exp_avg_sq"] < 0):
                raise ValueError("Negative second moment")
        ep = len(check.history) - 1
        begin = check.step - check.counts[ep]
        if check.step < check.counts[-1]:
            window_plan(d, cfg["order"], ep, check.cap, check.seen, begin)
        elif begin or check.seen:
            raise ValueError("Inconsistent end state")
        if (check.grad[:begin] < 0).any() or check.grad[begin:].count_nonzero():
            raise ValueError("Invalid partial gradient history")
        lr = LR * rate(check.step, check.counts[-1])
        np.testing.assert_allclose(
            [g["lr"] for g in check.opt.param_groups], lr, rtol=1e-12, atol=0
        )
        if terminal:
            from train import load_weights

            if check.step != signed["steps"] or ep != cfg["epochs"]:
                raise ValueError("Not a terminal snapshot")
            state = load_weights(run / "model.pt", "cpu")["weights"]
            if set(state) != set(check.model.state_dict()) or not all(
                torch.equal(state[k], v) for k, v in check.model.state_dict().items()
            ):
                raise ValueError("Exported model is not the terminal checkpoint")
        return dict(
            key=signed["key"],
            checkpoint=sha(check.last),
            step=check.step,
            total=signed["steps"],
            history=sha(check.log),
            complete_epochs=ep,
            position=begin,
            seen=check.seen,
            optimizer_tensors=len(check.opt.state),
            lr=lr,
            terminal_verified=terminal,
            peak_gradient=float(check.grad.max()),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("local", type=Path)
    cli.add_argument("--calibration", default="r1cal")
    cli.add_argument("--terminal", action="store_true")
    a = cli.parse_args()
    torch.set_num_threads(3)
    details = review_copy(a.root, a.local, a.calibration, terminal=a.terminal)
    path = a.root / "analysis" / f"replay-{details['step']}.json"
    path.parent.mkdir(exist_ok=True)
    save_json(details, path)
    print(details)
